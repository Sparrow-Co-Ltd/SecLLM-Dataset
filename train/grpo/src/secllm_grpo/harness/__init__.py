"""Boundary to the agent harness the policy is trained in.

``contracts`` (request and response wire format) and ``trace`` (the events the
trainer records while the harness runs) are part of this package. The harness
itself is not: ``port.AgentHarness`` lists what the trainer calls, and
``port.load_harness()`` finds the implementation.
"""
