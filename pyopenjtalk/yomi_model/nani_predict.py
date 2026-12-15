from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from ..types import NJDFeature


X_COLS = ["pos", "pos_group1", "pos_group2", "pron", "ctype", "cform"]
MODEL_DIR = Path(__file__).parent

# use_tsqyomi=True を指定する呼び出しや「何」を含まないテキストでは「何」のモデル推論は実行されないため、
# import 時に ONNX Runtime のワーカースレッドプールが不要に生成されないよう初回推論時に遅延ロードする
_session_lock = Lock()
_is_session_initialized = False
_enc_session: Any | None = None
_model_session: Any | None = None


def predict(input_njd: list[NJDFeature | None]) -> int:
    """
    直後形態素の文脈から「何」の読み（「ナニ」/「ナン」）を ONNX モデルで推定する。

    Args:
        input_njd (list[NJDFeature | None]): 直後1形態素分の NJDFeature。
            文末など後続がない場合は `[None]`

    Returns:
        int: 0 なら「ナニ」、1 なら「ナン」（ONNX Runtime 未導入時は常に 0）
    """

    if input_njd == [None]:
        return 0

    sessions = get_sessions()
    if sessions is None:
        return 0
    enc_session, model_session = sessions

    # 入力データを準備
    input_data = np.array([[njd[col] for col in X_COLS] for njd in input_njd if njd is not None])

    # OneHotEncoder で変換
    enc_input = {"input": input_data}
    enc_output = enc_session.run(None, enc_input)
    encoded_feature_array = np.asarray(enc_output[0], dtype=np.float32)

    # RandomForestClassifier の二クラス確率を取得
    ## ORT の二値ラベル生成はバージョンによって解釈が異なるため、明示された確率から判定する
    model_input = {"input": encoded_feature_array}
    model_output = model_session.run(None, model_input)
    probability_array = np.asarray(model_output[0], dtype=np.float32)

    return int(np.argmax(probability_array[0]))


def get_sessions() -> tuple[Any, Any] | None:
    """
    「何」の読み推定に用いる ONNX Runtime セッションを初回呼び出し時に初期化して返す。

    Returns:
        tuple[Any, Any] | None: `(enc_session, model_session)` の組（ONNX Runtime 未導入時は None）
    """

    global _is_session_initialized, _enc_session, _model_session

    if _is_session_initialized is True:
        if _enc_session is None or _model_session is None:
            return None
        return (_enc_session, _model_session)

    with _session_lock:
        if _is_session_initialized is False:
            try:
                from onnxruntime import InferenceSession

                loaded_enc_session = InferenceSession(
                    MODEL_DIR / "nani_enc.onnx",
                    providers=["CPUExecutionProvider"],
                )
                loaded_model_session = InferenceSession(
                    MODEL_DIR / "nani_model.onnx",
                    providers=["CPUExecutionProvider"],
                )
                _enc_session = loaded_enc_session
                _model_session = loaded_model_session
            except ImportError:
                # ONNX Runtime がインストールされていない場合は、モデルをロードしない
                # ONNX Runtime は onnxruntime (無印, CPU 版)・onnxruntime-gpu (CUDA 版)・onnxruntime-directml (DirectML 版) などが提供されている
                # ユーザーはこのうちいずれかのパッケージ「のみ」をインストールする必要があるため、ライブラリ側からは依存関係を明示できない
                print("Warning: ONNX Runtime is not installed. Nani prediction will be disabled.")
                print("Please install ONNX Runtime by `pip install pyopenjtalk-plus[onnxruntime]`")
                _enc_session = None
                _model_session = None
            _is_session_initialized = True

        if _enc_session is None or _model_session is None:
            return None
        return (_enc_session, _model_session)
