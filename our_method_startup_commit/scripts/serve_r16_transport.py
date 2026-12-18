"""Keep the unchanged R16 RPC service alive after invalid transport probes.

Only exceptions raised by packet decoding or a disconnected socket reach this
guard. The original server handles policy dispatch and policy exceptions itself.
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgbnav import server

original_serve_connection = server.serve_connection


def serve_connection(connection, policy):
    try:
        original_serve_connection(connection, policy)
    except (ValueError, OSError) as error:
        print('REJECTED_TRANSPORT ' + type(error).__name__ + ': ' + str(error), flush=True)


if __name__ == '__main__':
    server.serve_connection = serve_connection
    server.main()
