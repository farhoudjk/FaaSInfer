"""
Discrete event simulator for processing trace-based requests.
Tracks timing and collects distributional metrics.
"""
import heapq
from dataclasses import dataclass, field
from typing import List, Dict, Any
from collections import defaultdict
import numpy as np

from simfaasinfer.simulation.trace_generator import Request

# NOTE: we import CapacityPlanner at runtime in example. Here we do not force it.

@dataclass
class CompletedRequest:
    """Stores metrics for a completed request."""
    request_id: int
    arrived_at: float
    started_at: float
    completed_at: float
    ttft: float  # Time to first token (seconds)
    tpot: float  # Time per output token (seconds)
    total_latency: float
    num_prefill_tokens: int
    num_decode_tokens: int
    queuing_delay: float

    @property
    def e2e_latency(self) -> float:
        """End-to-end latency from arrival to completion."""
        return self.completed_at - self.arrived_at

@dataclass(order=True)
class Event:
    """Simulation event."""
    time: float
    event_type: str = field(compare=False)
    request: Any = field(compare=False, default=None)

class DiscreteEventSimulator:
    """
    Simulates request processing with queuing and resource constraints.
    Uses your CapacityPlanner for latency predictions.
    """
    def __init__(self,
                 capacity_planner,
                 system_config: Dict[str, Any],
                 model_spec: Any,
                 num_replicas: int = 1,
                 cold_start_prob: float = 0.0):
        """
        Args:
            capacity_planner: CapacityPlanner instance (must provide .simulate_request(...)
            system_config: Dict with tp, pp, batch_size
            model_spec: Object with num_layers, embedding_dim, prompt_len, gen_len
            num_replicas: Number of parallel serving replicas
            cold_start_prob: Probability of cold start (0.0 to 1.0)
        """
        self.planner = capacity_planner
        self.system_config = system_config
        self.model_spec = model_spec
        self.num_replicas = num_replicas
        self.cold_start_prob = cold_start_prob

        # Simulation state
        self.current_time = 0.0
        self.event_queue = []  # Priority queue of events
        self.active_requests = []  # Currently processing requests (list of dicts)
        self.completed_requests: List[CompletedRequest] = []
        self.pending_queue = []  # Waiting requests (FIFO)

        # Metrics collection
        self.metrics = defaultdict(list)

    def run_simulation(self, request_generator) -> List[CompletedRequest]:
        """
        Run discrete event simulation with the given request generator.

        Returns:
            List of CompletedRequest objects
        """
        print(f"\n🚀 Starting simulation with {self.num_replicas} replicas...")

        # Schedule all arrival events
        for request in request_generator.generate_requests():
            heapq.heappush(self.event_queue, Event(request.arrived_at, 'ARRIVAL', request))

        total_events = len(self.event_queue)
        processed_events = 0

        # Process events
        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            self.current_time = event.time

            if event.event_type == 'ARRIVAL':
                self._handle_arrival(event.request)
            elif event.event_type == 'COMPLETION':
                self._handle_completion(event.request)

            processed_events += 1
            if processed_events % 1000 == 0:
                print(f"   Processed {processed_events}/{total_events} events "
                      f"({processed_events/total_events*100:.1f}%) - "
                      f"Time: {self.current_time:.2f}s")

        print(f"✅ Simulation complete: {len(self.completed_requests)} requests processed")
        return self.completed_requests

    def _handle_arrival(self, request: Request):
        """Handle request arrival event."""
        # Check if we have available capacity
        if len(self.active_requests) < self.num_replicas:
            self._start_processing(request)
        else:
            # Queue the request (FIFO)
            self.pending_queue.append((self.current_time, request))

    def _start_processing(self, request: Request):
        """Start processing a request."""
        # Update model spec with request-specific values
        self.model_spec.prompt_len = request.num_prefill_tokens
        self.model_spec.gen_len = request.num_decode_tokens

        # Determine if cold start
        is_cold_start = np.random.random() < self.cold_start_prob

        # Get latency prediction from planner
        # Expected to return ms values in keys like 'TTFT_ms', 'TPOT_ms', 'Total_Latency_ms'
        prediction = self.planner.simulate_request(
            self.system_config,
            self.model_spec,
            is_cold_start=is_cold_start
        )

        # Convert ms to seconds
        ttft = prediction.get('TTFT_ms', 0.0) / 1000.0
        tpot = prediction.get('TPOT_ms', 0.0) / 1000.0
        total_latency = prediction.get('Total_Latency_ms', 0.0) / 1000.0

        # Schedule completion
        completion_time = self.current_time + total_latency
        heapq.heappush(self.event_queue, Event(completion_time, 'COMPLETION', request))

        # Track active request
        self.active_requests.append({
            'request': request,
            'started_at': self.current_time,
            'ttft': ttft,
            'tpot': tpot,
            'total_latency': total_latency
        })

    def _handle_completion(self, request: Request):
        """Handle request completion event."""
        # Find the active request
        active_idx = None
        for idx, active in enumerate(self.active_requests):
            if active['request'].request_id == request.request_id:
                active_idx = idx
                break

        if active_idx is None:
            # This can happen if completion was scheduled for a request that was already handled
            return

        active = self.active_requests.pop(active_idx)

        # Calculate queuing delay
        queuing_delay = active['started_at'] - request.arrived_at

        # Record completed request
        completed = CompletedRequest(
            request_id=request.request_id,
            arrived_at=request.arrived_at,
            started_at=active['started_at'],
            completed_at=self.current_time,
            ttft=active['ttft'],
            tpot=active['tpot'],
            total_latency=active['total_latency'],
            num_prefill_tokens=request.num_prefill_tokens,
            num_decode_tokens=request.num_decode_tokens,
            queuing_delay=queuing_delay
        )
        self.completed_requests.append(completed)

        # Process next queued request if any
        if self.pending_queue:
            _, next_request = self.pending_queue.pop(0)
            self._start_processing(next_request)
