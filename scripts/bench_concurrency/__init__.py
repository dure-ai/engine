"""Concurrency measurement for issues #69 and #120: does the async engine hold the target load, and does a read
wait behind the model calls, before and after the request cap? See README.md."""
