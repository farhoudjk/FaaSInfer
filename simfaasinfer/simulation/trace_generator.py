"""
Trace-based request generator for distributional validation.
Similar to Vidur's TraceRequestGenerator.
"""
import pandas as pd
import numpy as np
from dataclasses import dataclass
from typing import Iterator, Optional

@dataclass
class Request:
    """Represents a single inference request."""
    request_id: int
    arrived_at: float  # seconds since simulation start
    num_prefill_tokens: int
    num_decode_tokens: int
    session_id: Optional[int] = None

class TraceRequestGenerator:
    """
    Generates requests from a trace file (CSV).
    Expected columns: arrived_at, num_prefill_tokens, num_decode_tokens, [session_id]
    """
    def __init__(self, trace_file: str,
                 prefill_scale: float = 1.0,
                 decode_scale: float = 1.0,
                 time_scale: float = 1.0):
        self.trace_file = trace_file
        self.prefill_scale = prefill_scale
        self.decode_scale = decode_scale
        self.time_scale = time_scale
        self._load_trace()

    def _load_trace(self):
        """Load and preprocess the trace file."""
        print(f"📂 Loading trace from {self.trace_file}...")
        df = pd.read_csv(self.trace_file)

        # Validate required columns
        required = ['arrived_at', 'num_prefill_tokens', 'num_decode_tokens']
        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Trace file missing columns: {missing}")

        # Apply scaling
        df['num_prefill_tokens'] = (df['num_prefill_tokens'] * self.prefill_scale).astype(int).clip(lower=1)
        df['num_decode_tokens'] = (df['num_decode_tokens'] * self.decode_scale).astype(int).clip(lower=1)
        df['arrived_at'] = df['arrived_at'] * self.time_scale

        # Ensure session_id column exists
        if 'session_id' not in df.columns:
            df['session_id'] = None

        # Sort by arrival time
        df = df.sort_values('arrived_at').reset_index(drop=True)

        self.trace_df = df
        print(f"✅ Loaded {len(df)} requests spanning {df['arrived_at'].max():.2f} seconds")
        print(f"   Prefill tokens: min={df['num_prefill_tokens'].min()}, "
              f"max={df['num_prefill_tokens'].max()}, "
              f"mean={df['num_prefill_tokens'].mean():.1f}")
        print(f"   Decode tokens: min={df['num_decode_tokens'].min()}, "
              f"max={df['num_decode_tokens'].max()}, "
              f"mean={df['num_decode_tokens'].mean():.1f}")

    def generate_requests(self) -> Iterator[Request]:
        """Yield Request objects in arrival order."""
        for idx, row in self.trace_df.iterrows():
            yield Request(
                request_id=idx,
                arrived_at=row['arrived_at'],
                num_prefill_tokens=int(row['num_prefill_tokens']),
                num_decode_tokens=int(row['num_decode_tokens']),
                session_id=row.get('session_id')
            )

    def get_trace_duration(self) -> float:
        """Return total duration of trace in seconds."""
        return self.trace_df['arrived_at'].max()

    def get_total_requests(self) -> int:
        """Return total number of requests in trace."""
        return len(self.trace_df)
