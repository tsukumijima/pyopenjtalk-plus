import subprocess
import sys
from typing import cast

import numpy as np
import pytest

from pyopenjtalk.types import NJDFeature
from pyopenjtalk.yomi_model import nani_predict


@pytest.mark.parametrize(
    ("pronunciation", "pos_group1", "pos_group2", "expected"),
    [
        ("ヲ", "格助詞", "一般", 0),
        ("ノ", "連体化", "*", 1),
        ("デス’", "*", "*", 1),
        ("ダロ", "*", "*", 1),
    ],
)
def test_nani_predict_uses_explicit_binary_probabilities(
    pronunciation: str,
    pos_group1: str,
    pos_group2: str,
    expected: int,
) -> None:
    """明示的な二クラス確率から、旧 ORT と同じ predict() の判定結果を復元できる。"""

    pytest.importorskip("onnxruntime")

    # predict() が参照する6フィールドだけを用意し、文法規則を経由せずモデル単体を検証
    feature = cast(
        NJDFeature,
        {
            "pos": "助詞",
            "pos_group1": pos_group1,
            "pos_group2": pos_group2,
            "pron": pronunciation,
            "ctype": "*",
            "cform": "*",
        },
    )

    assert nani_predict.predict([feature]) == expected


def test_nani_model_exposes_probability_tensor() -> None:
    """nani_model がクラスラベルに依存しない二クラス確率テンソルを返すことを確認する。"""

    pytest.importorskip("onnxruntime")
    sessions = nani_predict.get_sessions()
    if sessions is None:
        pytest.fail("ONNX Runtime sessions were not initialized")
    enc_session, model_session = sessions

    # ORT 1.26 で挙動が変化した「何を」の特徴量をモデルへ直接入力
    input_data = np.array([["助詞", "格助詞", "一般", "ヲ", "*", "*"]])
    encoded_features = np.asarray(
        enc_session.run(None, {"input": input_data})[0],
        dtype=np.float32,
    )
    model_outputs = model_session.run(None, {"input": encoded_features})
    probability_array = np.asarray(model_outputs[0], dtype=np.float32)

    assert len(model_outputs) == 1
    np.testing.assert_allclose(
        probability_array,
        np.array([[0.6357111, 0.3642888]], dtype=np.float32),
        atol=1e-6,
    )


def test_nani_sessions_are_lazily_initialized_and_cached() -> None:
    """
    pyopenjtalk の import 時や文末 `[None]` の判定時には ONNX Runtime セッションを生成せず、
    実際にモデル推論が必要になった初回呼び出し時のみ初期化してキャッシュすることを確認する。
    """

    pytest.importorskip("onnxruntime")
    script = (
        "import pyopenjtalk\n"
        "from pyopenjtalk.yomi_model import nani_predict\n"
        "assert nani_predict._is_session_initialized is False\n"
        "assert nani_predict._enc_session is None\n"
        "assert nani_predict._model_session is None\n"
        "assert nani_predict.predict([None]) == 0\n"
        "assert nani_predict._is_session_initialized is False\n"
        "feature = {'pos': '助詞', 'pos_group1': '連体化', 'pos_group2': '*', 'pron': 'ノ', 'ctype': '*', 'cform': '*'}\n"
        "assert nani_predict.predict([feature]) == 1\n"
        "assert nani_predict._is_session_initialized is True\n"
        "first_sessions = (nani_predict._enc_session, nani_predict._model_session)\n"
        "assert first_sessions[0] is not None and first_sessions[1] is not None\n"
        "assert nani_predict.predict([feature]) == 1\n"
        "assert (nani_predict._enc_session, nani_predict._model_session) == first_sessions\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
