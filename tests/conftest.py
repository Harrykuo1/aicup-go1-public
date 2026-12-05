"""官方資料集附的樣本 ``tests/fixtures/sample_train_A.csv`` 不隨 repo 散布；沒有這個檔時，用到它的測試檔整個略過。

「用到」＝測試檔裡出現這個檔名，或從另一個用到它的測試檔匯入東西。
"""

import re
from pathlib import Path

import pytest

HERE = Path(__file__).parent
SAMPLE = HERE / "fixtures" / "sample_train_A.csv"
IMPORT = re.compile(r"^\s*(?:from (test_\w+) import|import (test_\w+))", re.MULTILINE)


def needs_sample(path: Path, memo: dict[Path, bool]) -> bool:
    if path in memo:
        return memo[path]
    memo[path] = False
    text = path.read_text(encoding="utf-8")
    found = SAMPLE.name in text
    for m in IMPORT.finditer(text):
        other = HERE / f"{m.group(1) or m.group(2)}.py"
        if other.exists() and needs_sample(other, memo):
            found = True
    memo[path] = found
    return found


def pytest_collection_modifyitems(config, items):
    if SAMPLE.exists():
        return
    skip = pytest.mark.skip(reason="需要官方資料集附的 sample_train_A.csv（放在 tests/fixtures/）")
    memo: dict[Path, bool] = {}
    for item in items:
        if needs_sample(Path(str(item.fspath)), memo):
            item.add_marker(skip)
