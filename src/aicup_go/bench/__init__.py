"""Local evaluation: official scorers, benchmark generation and comparison statistics.

Everything here is built from the official *training* set. "sealed" is a held-out fold of the
training set that is kept out of day-to-day development, and ``answers/`` holds the answers of these
local practice questions; none of it is the official test data.
"""
