"""Milestone 4a: speculative decoding.

Order: verify.verify_greedy -> ngram.NgramProposer (prompt lookup) ->
verify.rejection_sample (lossless sampling) -> draft.DraftModelProposer ->
wire into the engine (k draft tokens scored in one target forward).
Measure: acceptance rate, mean accepted length, end-to-end tokens/s vs k.
"""
