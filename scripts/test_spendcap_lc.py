import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace as U

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spendcap_lc as S  # noqa: E402

led = Path(tempfile.mkdtemp()) / "l.json"
m = S.LCMeter(10, "claude-haiku-5-5", ledger=led)
m.charge(U(input_tokens=1000, cache_creation_input_tokens=0, cache_read_input_tokens=0, output_tokens=10))
short = 1000 * 0.10 / 1e6 + 10 * 0.50 / 1e6
assert abs(m.spent - short) < 1e-12, m.spent
m.charge(U(input_tokens=10, cache_creation_input_tokens=0, cache_read_input_tokens=150_000, output_tokens=10))
long_ = (10 + 0.1 * 150_000) * 0.50 / 1e6 + 10 * 2.50 / 1e6
assert abs(m.spent - short - long_) < 1e-12, m.spent
assert m.n_long == 1 and S.CL.json.loads(led.read_text())["n_long"] == 1
m.charge(U(input_tokens=1000, cache_creation_input_tokens=0, cache_read_input_tokens=0, output_tokens=10))
assert abs(m.spent - 2 * short - long_) < 1e-12        # rate resets after a long prompt
m2 = S.LCMeter(10, "claude-haiku-5-5", margin=1.1)
m2.charge(U(input_tokens=1000, cache_creation_input_tokens=0, cache_read_input_tokens=0, output_tokens=10))
assert abs(m2.spent - 1.1 * short) < 1e-12
print("SPENDCAP_LC TEST OK")
