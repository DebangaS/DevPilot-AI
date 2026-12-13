# DevPilot-AI

## Local-only API

Run the API on the loopback interface:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

The application also rejects requests whose direct client address is not a
loopback address. Do not publish the service through a reverse proxy, tunnel,
container port mapping, or other network forwarding setup. The API has no user
authentication and treats processes running on the same machine as trusted.

The `/chat` and `/autonomous` request schemas do not accept overwrite grants.
Existing files cannot be overwritten through these endpoints; overwrite grants
remain an internal trusted-call capability. The filesystem tools continue to
restrict access to the configured workspace.
