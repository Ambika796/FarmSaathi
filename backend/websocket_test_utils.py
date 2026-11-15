"""Helpers for authenticated WebSocket integration tests."""

from contextlib import contextmanager


class _AuthenticatedWebSocket:
    def __init__(self, websocket):
        self._websocket = websocket
        self._authenticated = False

    def __getattr__(self, name):
        return getattr(self._websocket, name)

    def send_json(self, data, *args, **kwargs):
        if not self._authenticated:
            import main

            payload = dict(data)
            session_id = payload.get("session_id")
            store = main.conversation_store
            if session_id:
                session_id, session_token = store.create_session(
                    session_id=session_id
                )
            else:
                session_id, session_token = store.create_session()
            payload["session_id"] = session_id
            payload["session_token"] = session_token
            data = payload
            self._authenticated = True
        self._websocket.send_json(data, *args, **kwargs)


@contextmanager
def authenticated_websocket(client):
    with client.websocket_connect("/ws") as websocket:
        yield _AuthenticatedWebSocket(websocket)
