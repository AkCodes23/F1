import os

# NumPy's maths library reserves over 1 GB for its threads on a 32-thread computer, and nothing here uses them.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
