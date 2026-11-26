import json, sys
from pathlib import Path
from colab_cli.common import SessionState
from colab_cli.commands.ssh import _build_ws_url, _connect_websocket, _bridge_proxy_mode

name = sys.argv[1]
pubkey_path = Path(sys.argv[2]).expanduser()
sessions = json.loads(Path("~/.config/colab-cli/sessions.json").expanduser().read_text())
sess = SessionState.model_validate(sessions[name])
url = _build_ws_url(sess, "proxy")
pubkey = pubkey_path.read_text().strip()
ws = _connect_websocket(url, pubkey)
sys.exit(_bridge_proxy_mode(ws))
