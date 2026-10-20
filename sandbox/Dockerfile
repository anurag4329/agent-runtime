# Test runner for agent workspaces: Python + pytest, nothing else. Containers start with
# --network none, --read-only, a non-root user and memory/CPU/PID limits (see sandbox.py).
FROM python:3.12-slim
RUN pip install --no-cache-dir pytest==8.4.2
USER 1000:1000
