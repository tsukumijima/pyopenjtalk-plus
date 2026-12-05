from __future__ import annotations

import platform
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from threading import Condition, Lock
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, PrivateAttr, computed_field, model_validator

from ..types import ONNXProvider


# モデル、トークナイザー、メタデータの組み合わせを同一スナップショットへ固定する
_MODEL_REPOSITORY = "Aivis-Project/tsqyomi-models"
_MODEL_REVISION = "917a89d2c93420d1c43213c1e0232b25f7a6aa5f"
_MODEL_FILES = {
    "model": "v6/model.onnx",
    "tokenizer": "v6/tokenizer.json",
    "metadata": "v6/metadata.json",
}


class TargetWindowOverflowError(ValueError):
    """全対象が1つのモデル入力窓に同時には収まらない場合に送出する。"""


@dataclass(frozen=True)
class ReadingTarget:
    """
    同じ本文内の1対象と到達可能な発音候補を表す。

    Attributes:
        char_span (tuple[int, int]): 正規化本文上の対象表層の半開区間
        surface (str): 対象表層
        pronunciations (tuple[str, ...]): 候補グラフ上で到達可能な発音 (重複なし)
    """

    char_span: tuple[int, int]
    surface: str
    pronunciations: tuple[str, ...]


@dataclass(frozen=True)
class ReadingPrediction:
    """
    1対象について選択した発音と候補ごとのスコアを保持する。

    Attributes:
        pronunciation (str): 選んだ発音
        scores (tuple[float, ...]): `pronunciations` と同じ順序の対数事後スコア (候補ごと)
    """

    pronunciation: str
    scores: tuple[float, ...]


class TsqyomiMetadata(BaseModel):
    """
    tsqyomi の ONNX モデルが参照するメタデータ。

    Attributes:
        schema_version (Literal["v3"]): メタデータ契約の識別子
        model_max_length (int): トークナイザー入力の最大系列長
        class_index_by_surface_and_pronunciation (dict[str, dict[str, int]]):
            表層ごとの発音と ONNX 出力列の対応
        preserve_dictionary_default_pronunciations (tuple[tuple[str, str], ...]):
            学習データがないのに辞書既定読みが正しい (surface, 発音) ペア
    """

    schema_version: Literal["v3"]
    model_max_length: int
    # 学習時に入力を挟んだ特殊トークン ID
    # None の場合はトークナイザー既定の後処理に任せる
    leading_token_id: int | None = None
    trailing_token_id: int | None = None
    class_index_by_surface_and_pronunciation: dict[str, dict[str, int]]
    preserve_dictionary_default_pronunciations: tuple[tuple[str, str], ...] = ()
    _surfaces_by_first_character: dict[str, tuple[str, ...]] = PrivateAttr()

    @computed_field  # type: ignore[prop-decorator]
    @property
    def model_scored_surfaces(self) -> frozenset[str]:
        """
        モデルが推論対象とする表層集合を返す。

        Returns:
            frozenset[str]: `class_index_by_surface_and_pronunciation` のキー集合
        """

        return frozenset(self.class_index_by_surface_and_pronunciation)

    @property
    def surfaces_by_first_character(self) -> dict[str, tuple[str, ...]]:
        """
        推論対象表層の先頭文字別索引を返す。

        Returns:
            dict[str, tuple[str, ...]]: `validate_reading_classes()` 実行時に構築した索引
        """

        return self._surfaces_by_first_character

    @staticmethod
    def _index_surfaces_by_first_character(
        surfaces: frozenset[str],
    ) -> dict[str, tuple[str, ...]]:
        """
        推論対象表層を先頭文字別・長さ降順へ索引化する。

        Args:
            surfaces (frozenset[str]): モデルが推論対象とする表層の集合

        Returns:
            dict[str, tuple[str, ...]]: 先頭文字から、長い表層を優先した表層列への索引
        """

        indexed: dict[str, list[str]] = {}
        for surface in surfaces:
            indexed.setdefault(surface[0], []).append(surface)
        return {
            character: tuple(sorted(values, key=lambda surface: (-len(surface), surface)))
            for character, values in indexed.items()
        }

    @model_validator(mode="after")
    def validate_reading_classes(self) -> TsqyomiMetadata:
        """
        出力列と表層別の読みクラス定義が完全に対応することを検証する。
        検証成功時に `surfaces_by_first_character` をロードする。

        Returns:
            TsqyomiMetadata: 検証済みの自身

        Raises:
            ValueError: 表層集合・発音候補・出力列が v3 仕様と一致しない場合
        """

        if (self.leading_token_id is None) != (self.trailing_token_id is None):
            raise ValueError("leading_token_id and trailing_token_id must be specified together")
        if any(surface == "" for surface in self.model_scored_surfaces):
            raise ValueError("model-scored surfaces must not be empty")
        for pronunciation_mapping in self.class_index_by_surface_and_pronunciation.values():
            if len(pronunciation_mapping) < 2:
                raise ValueError("each model-scored surface must have at least two pronunciations")
            if any(class_index < 0 for class_index in pronunciation_mapping.values()):
                raise ValueError("reading class index must not be negative")
        self._surfaces_by_first_character = self._index_surfaces_by_first_character(
            self.model_scored_surfaces
        )
        return self

    @classmethod
    def load(
        cls,
        path: Path,
    ) -> TsqyomiMetadata:
        """
        メタデータ JSON から推論に必要な値を読み込む。

        Args:
            path (Path): メタデータ JSON のパス

        Returns:
            TsqyomiMetadata: モデル設定
        """

        # 未定義の JSON 項目は Pydantic の標準動作で無視し、推論が参照する項目だけを検証する
        return cls.model_validate_json(path.read_bytes())


class TsqyomiModel:
    """
    トークナイザー、ONNX セッション、メタデータを1組で保持する推論エンジン。

    NOTE:
        ONNX Runtime は CPU / CUDA では同一 `InferenceSession` への並行 `run()` をスレッドセーフとしている。
        DirectML EP は同一セッションへの並行 `Run()` をサポートしないため、ロード時に DML が有効なら
        本クラス内で `session.run()` を直列化する。利用側が EP ごとに排他を意識する必要はない。
    """

    def __init__(
        self,
        tokenizer: Any,
        session: Any,
        metadata: TsqyomiMetadata,
    ) -> None:
        """
        トークナイザー、ONNX セッション、メタデータを1つのモデル参照へまとめる。

        Args:
            tokenizer (Any): `tokenizers.Tokenizer` のロード済みインスタンス
            session (Any): `onnxruntime.InferenceSession` のロード済みインスタンス
            metadata (TsqyomiMetadata): 検証済みのモデル設定
        """

        self.tokenizer = tokenizer
        self.session = session
        self.metadata = metadata
        # DirectML だけは ORT 本体が mutex を付けないため、同一セッションの Run() をここで直列化する
        self._inference_lock = Lock() if "DmlExecutionProvider" in session.get_providers() else None

        # 学習は AutoTokenizer の cls/sep で入力を挟む一方、tokenizer.json 既定の後処理は
        # <s>/</s> を付けるため、metadata に学習時の枠があるときは必ずそちらを使う
        ## この差異が過去に僅差候補の読み選択が反転する (誤読の一因) 不具合を起こしていた
        if metadata.leading_token_id is not None and metadata.trailing_token_id is not None:
            self._leading_token_id = metadata.leading_token_id
            self._trailing_token_id = metadata.trailing_token_id
        else:
            empty_encoding = tokenizer.encode("")
            if len(empty_encoding.ids) != 2 or empty_encoding.special_tokens_mask != [1, 1]:
                raise ValueError(
                    "tsqyomi tokenizer must add one leading and one trailing special token"
                )
            self._leading_token_id = empty_encoding.ids[0]
            self._trailing_token_id = empty_encoding.ids[1]

    @staticmethod
    def validate_onnx_contract(session: Any, metadata: TsqyomiMetadata) -> None:
        """
        ONNX の入出力と読みクラスの列数がメタデータ上で一致することを検査する。

        Args:
            session (Any): 初期化済みの `onnxruntime.InferenceSession`
            metadata (TsqyomiMetadata): 検証済みのモデル設定

        Raises:
            ValueError: ONNX の入出力名、型、クラス数が v3 仕様と一致しない場合
        """

        # 入力名だけ一致して型が異なる ONNX モデルも、ONNX Runtime の実行時エラーより先に拒否する
        actual_inputs = {value.name: value.type for value in session.get_inputs()}
        expected_inputs = {
            "input_ids": "tensor(int64)",
            "attention_mask": "tensor(int64)",
            "target_mask": "tensor(bool)",
        }
        if actual_inputs != expected_inputs:
            raise ValueError(f"tsqyomi ONNX inputs do not match the v3 contract: {actual_inputs}")

        # 出力の末尾次元を固定し、別世代の読みクラス順を誤って組み合わせない
        outputs = session.get_outputs()
        if len(outputs) != 1 or outputs[0].name != "reading_class_logits":
            raise ValueError("tsqyomi ONNX must expose only reading_class_logits")
        output = outputs[0]
        if output.type != "tensor(float)":
            raise ValueError("tsqyomi ONNX reading_class_logits must be float32")
        if len(output.shape) != 3:
            raise ValueError("tsqyomi ONNX output must have batch, target, and class dimensions")
        class_count = output.shape[2]
        if isinstance(class_count, int):
            referenced_indices = {
                class_index
                for pronunciation_mapping in metadata.class_index_by_surface_and_pronunciation.values()
                for class_index in pronunciation_mapping.values()
            }
            if referenced_indices != set(range(class_count)):
                raise ValueError(
                    "tsqyomi metadata must reference every ONNX output class exactly by index"
                )

    def _run_onnx_session(self, model_inputs: dict[str, Any]) -> Any:
        """
        ONNX Runtime へ推論を委譲する。
        DirectML 利用時は同一セッションへの並行 Run() を内部ロックで直列化する。

        Args:
            model_inputs (dict[str, Any]): `session.run()` へ渡す入力テンソル

        Returns:
            Any: `reading_class_logits` の生出力
        """

        if self._inference_lock is not None:
            with self._inference_lock:
                return self.session.run(["reading_class_logits"], model_inputs)[0]
        return self.session.run(["reading_class_logits"], model_inputs)[0]

    def predict(
        self,
        text: str,
        targets: tuple[ReadingTarget, ...],
    ) -> tuple[ReadingPrediction, ...]:
        """
        本文内の対象読みを推論する。
        全対象が1入力窓に収まる場合は ONNX を1回だけ実行し、収まらない場合は対象列を分割して再帰する。

        Args:
            text (str): 入力本文
            targets (tuple[ReadingTarget, ...]): 同じ本文にある対象と候補発音

        Returns:
            tuple[ReadingPrediction, ...]: 入力順の対象別予測。`targets` が空なら空タプル

        Raises:
            TargetWindowOverflowError: 単一対象が入力窓に収まらない場合
            ValueError: 候補発音が空、対象が重なる、tokenizer が span を保持できない等
        """

        if len(targets) == 0:
            return ()
        try:
            return self._predict_single_window(text, targets)
        except TargetWindowOverflowError:
            if len(targets) == 1:
                raise
        # 二分した各区間は順次実行し、長文の対象数に比例した巨大バッチを作らない
        middle = len(targets) // 2
        return (
            *self.predict(text, targets[:middle]),
            *self.predict(text, targets[middle:]),
        )

    def _predict_single_window(
        self,
        text: str,
        targets: tuple[ReadingTarget, ...],
    ) -> tuple[ReadingPrediction, ...]:
        """
        全対象を1つのモデル入力窓へ載せて ONNX 推論を1回実行する。

        Args:
            text (str): 入力本文
            targets (tuple[ReadingTarget, ...]): 同じ本文にある対象と候補発音

        Returns:
            tuple[ReadingPrediction, ...]: 入力順の対象別予測

        Raises:
            TargetWindowOverflowError: 全対象が1入力窓に収まらない場合
            ValueError: 候補発音が空、対象が重なる、tokenizer が span を保持できない等
        """

        if len(targets) == 0:
            raise ValueError("targets must not be empty")

        # 循環インポート回避のためここでインポート
        from .inference import canonicalize_pronunciation

        ordered_targets = tuple(sorted(targets, key=lambda target: target.char_span))
        for previous, current in pairwise(ordered_targets):
            if previous.char_span[1] > current.char_span[0]:
                raise ValueError("targets must not overlap")
        boundaries = sorted(
            {
                0,
                len(text),
                *(target.char_span[0] for target in ordered_targets),
                *(target.char_span[1] for target in ordered_targets),
            }
        )
        content_ids: list[int] = []
        content_offsets: list[tuple[int, int]] = []
        for segment_start, segment_end in pairwise(boundaries):
            # MeCab が確定した対象境界で部分語分割も切り、助詞を対象表現へ混入させない
            segment_encoding = self.tokenizer.encode(
                text[segment_start:segment_end],
                add_special_tokens=False,
            )
            content_ids.extend(segment_encoding.ids)
            content_offsets.extend(
                (start + segment_start, end + segment_start)
                for start, end in segment_encoding.offsets
            )
        positions_by_target: list[list[int]] = []
        for target in ordered_targets:
            if text[target.char_span[0] : target.char_span[1]] != target.surface:
                raise ValueError("target span does not match surface")
            positions = [
                index
                for index, (start, end) in enumerate(content_offsets)
                if start < target.char_span[1] and end > target.char_span[0]
            ]
            if len(positions) == 0:
                raise ValueError("tokenizer did not preserve target span")
            positions_by_target.append(positions)

        # 全対象を残す最小窓を求め、余った長さを左右の文脈へ均等に配る
        required_start = min(positions[0] for positions in positions_by_target)
        required_end = max(positions[-1] for positions in positions_by_target) + 1
        if required_end - required_start > self.metadata.model_max_length - 2:
            raise TargetWindowOverflowError("all targets do not fit in one model input window")
        context_capacity = self.metadata.model_max_length - 2 - (required_end - required_start)
        window_start = max(0, required_start - context_capacity // 2)
        window_start = min(
            window_start, max(0, len(content_ids) - self.metadata.model_max_length + 2)
        )
        window_end = min(len(content_ids), window_start + self.metadata.model_max_length - 2)
        input_id_values = [
            self._leading_token_id,
            *content_ids[window_start:window_end],
            self._trailing_token_id,
        ]
        target_mask = np.zeros((1, len(ordered_targets), len(input_id_values)), dtype=np.bool_)
        for target_index, positions in enumerate(positions_by_target):
            shifted_positions = [position - window_start + 1 for position in positions]
            if any(
                position <= 0 or position >= len(input_id_values) - 1
                for position in shifted_positions
            ):
                raise ValueError("target span was truncated from the shared model input")
            target_mask[0, target_index, shifted_positions] = True
        input_ids = np.asarray([input_id_values], dtype=np.int64)
        attention_mask = np.ones_like(input_ids)
        model_inputs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "target_mask": target_mask,
        }
        logits = self._run_onnx_session(model_inputs)
        class_logits = np.asarray(logits, dtype=np.float32)[0]
        predictions_by_span: dict[tuple[int, int], ReadingPrediction] = {}
        for target, target_logits in zip(ordered_targets, class_logits, strict=True):
            try:
                class_indices = self.metadata.class_index_by_surface_and_pronunciation[
                    target.surface
                ]
            except KeyError as ex:
                raise ValueError(
                    f"metadata has no reading classes for surface: {target.surface}"
                ) from ex
            scores: list[float] = []
            for pronunciation in target.pronunciations:
                try:
                    # メタデータは四つ仮名と助詞の「ヲ」を発音形に正規化した表記で読みクラスを索引するため、
                    # 辞書の生の発音欄 (例: 月=ヅキ) に対し、同じ正規化を適用してから引く
                    class_index = class_indices[canonicalize_pronunciation(pronunciation)]
                except KeyError as ex:
                    raise ValueError(
                        "metadata has no reading classes for pronunciation: "
                        f"{target.surface}/{pronunciation}"
                    ) from ex
                scores.append(float(target_logits[class_index]))
            selected_index = int(np.argmax(np.asarray(scores)))
            predictions_by_span[target.char_span] = ReadingPrediction(
                target.pronunciations[selected_index],
                tuple(scores),
            )
        # 呼び出し側の targets 順を保つため、内部では文字位置順に並べ替えてから元順で返す
        return tuple(predictions_by_span[target.char_span] for target in targets)


_lifecycle_lock = Lock()
_lifecycle_condition = Condition(_lifecycle_lock)
_loaded_model: TsqyomiModel | None = None
_is_model_loading = False


def _resolve_onnx_providers(
    onnxruntime: Any,
    onnx_providers: Sequence[ONNXProvider] | None,
) -> list[ONNXProvider]:
    """
    要求された実行プロバイダを検査し、未指定時は利用可能なプロバイダを自動選択する。

    Args:
        onnxruntime (Any): import 済みの ONNX Runtime モジュール
        onnx_providers (Sequence[ONNXProvider] | None): 利用者が指定した実行プロバイダ順

    Returns:
        list[ONNXProvider]: ONNX Runtime へ渡す実行プロバイダ設定

    Raises:
        RuntimeError: 指定した実行プロバイダが利用できない場合
    """

    available_providers = set(onnxruntime.get_available_providers())
    # 自動選択では CUDA を優先し、使えないときの次候補として CPU も列挙する
    if onnx_providers is None:
        requested_providers: list[ONNXProvider] = []
        if "CUDAExecutionProvider" in available_providers:
            requested_providers.append("CUDAExecutionProvider")
        requested_providers.append("CPUExecutionProvider")
    else:
        requested_providers = list(onnx_providers)

    missing_providers = [
        provider if isinstance(provider, str) else provider[0]
        for provider in requested_providers
        if (provider if isinstance(provider, str) else provider[0]) not in available_providers
    ]
    if len(missing_providers) > 0:
        raise RuntimeError(
            f"requested ONNX Runtime Execution Providers are unavailable: {missing_providers}"
        )
    return requested_providers


def _verify_session_providers(
    session: Any,
    resolved_providers: Sequence[ONNXProvider],
    allow_provider_fallback: bool,
) -> None:
    """
    要求した最優先の実行プロバイダがセッションで実際に有効化されたことを検査する。
    インストール済みでもランタイム不備 (CUDA ライブラリ欠落等) で初期化に失敗したプロバイダは、
    ONNX Runtime が例外を出さず暗黙的に後続プロバイダへ切り替えるため、
    セッション作成後の実プロバイダを検査しないと意図せず CPU にフォールバックされる問題を検出できない。

    Args:
        session (Any): 作成済みの `onnxruntime.InferenceSession`
        resolved_providers (Sequence[ONNXProvider]): 要求した実行プロバイダ順
        allow_provider_fallback (bool): 後続プロバイダへのフォールバックを許可するか

    Raises:
        RuntimeError: 最優先プロバイダが有効化されず、フォールバックも許可されていない場合
    """

    if allow_provider_fallback is True:
        return
    requested_head = (
        resolved_providers[0]
        if isinstance(resolved_providers[0], str)
        else resolved_providers[0][0]
    )
    active_providers = list(session.get_providers())
    if active_providers[0] != requested_head:
        raise RuntimeError(
            f"ONNX Runtime did not activate the requested provider: {requested_head} "
            f"(active: {active_providers}); pass onnx_providers=['CPUExecutionProvider'] to run on CPU "
            "intentionally, or allow_provider_fallback=True to permit fallback "
            "to another provider"
        )


def _load_model_from_paths(
    model_path: Path,
    tokenizer_path: Path,
    metadata_path: Path,
    onnx_providers: Sequence[ONNXProvider] | None,
    allow_provider_fallback: bool,
    *,
    cpu_num_threads: int | None,
    enable_cpu_mem_arena: bool | None,
    onnx_session_options: Any | None,
) -> TsqyomiModel:
    """
    ダウンロード済みのモデルファイルからモデルをロードする。

    Args:
        model_path (Path): ONNX モデルのパス
        tokenizer_path (Path): トークナイザー JSON のパス
        metadata_path (Path): メタデータ JSON のパス
        onnx_providers (Sequence[ONNXProvider] | None): ONNX Runtime の実行プロバイダ順
        allow_provider_fallback (bool): 最優先プロバイダが初期化に失敗したときに
            後続プロバイダでの継続を許可するか (デフォルト: True)
        cpu_num_threads (int | None): ONNX Runtime の演算子内並列スレッド数 (`intra_op_num_threads`)。None なら変更しない
        enable_cpu_mem_arena (bool | None): CPU のメモリアリーナを使うか。None なら変更しない
        onnx_session_options (Any | None): セッションの作成に使う `onnxruntime.SessionOptions`。None なら既定の設定で新しく作る

    Returns:
        TsqyomiModel: 構築したモデル

    Raises:
        ImportError: tsqyomi または ONNX Runtime の追加依存が導入されていない場合
        RuntimeError: 最優先プロバイダがセッションで有効化されず、フォールバックも許可されていない場合
    """

    # 通常の G2P 利用ではモデル推論用の追加依存を読み込まない
    try:
        import onnxruntime
    except ImportError as ex:
        raise ImportError(
            "tsqyomi requires ONNX Runtime; install `pyopenjtalk-plus[onnxruntime]` for CPU "
            "or install an ONNX Runtime variant suitable for the execution environment"
        ) from ex
    try:
        from tokenizers import Tokenizer
    except ImportError as ex:
        raise ImportError(
            "tsqyomi requires optional dependencies; install `pyopenjtalk-plus[tsqyomi]`"
        ) from ex

    # onnx_providers が指定されていない場合、ここで自動選択される
    resolved_providers = _resolve_onnx_providers(onnxruntime, onnx_providers)

    # 固定リビジョンから個別に取得した各ファイルを、その実パスからロードする
    metadata = TsqyomiMetadata.load(metadata_path)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    # 学習時の右側切り捨て設定が残っていても、256部分語の対象中央窓を作る前の系列長を測る
    ## 対象を失わない窓は `predict()` が構築するため、トークナイザー側の自動切り捨ては使用しない
    tokenizer.no_truncation()
    tokenizer.no_padding()

    # ONNX Runtime 1.24〜1.29 では、GeluFusionL2 最適化が FP16 の GELU を CPU 実装のない com.microsoft.Gelu にまとめてしまうため、Linux arm64 環境で CPU 推論を行うとセッション作成に失敗する (microsoft/onnxruntime#32386)
    # ONNX Runtime 側の修正 (microsoft/onnxruntime#32431) を含むバージョンがリリースされるまでは、Linux arm64 環境で最初の実行プロバイダが CPU のときだけこの最適化を無効化する
    ## CUDA でこの最適化を無効化すると推論が遅くなるため、安全のため上記以外の環境には適用しない
    disabled_optimizers: list[str] = []
    first_provider_name = ""
    if resolved_providers:
        first_provider = resolved_providers[0]
        first_provider_name = (
            first_provider if isinstance(first_provider, str) else first_provider[0]
        )
    if (
        platform.system() == "Linux"
        and platform.machine() in ("aarch64", "arm64")
        and first_provider_name == "CPUExecutionProvider"
    ):
        disabled_optimizers.append("GeluFusionL2")

    # 推論セッションの設定は、渡された SessionOptions か ONNX Runtime の既定の設定から始める
    ## 渡された SessionOptions には、明示された設定項目だけを上書きする
    sess_options = (
        onnx_session_options if onnx_session_options is not None else onnxruntime.SessionOptions()
    )
    # 1台のマシンで複数のプロセスを動かす場合などに備え、指定された場合だけ CPU のスレッド数を制限する
    if cpu_num_threads is not None:
        sess_options.intra_op_num_threads = cpu_num_threads
    # 指定された場合だけメモリアリーナの使用を切り替える
    ## CPU 推論では入力長によってアリーナが確保したメモリが漸増することがあり、False にするとわずかな速度低下と引き換えにそれを抑えられる
    if enable_cpu_mem_arena is not None:
        sess_options.enable_cpu_mem_arena = enable_cpu_mem_arena

    # ONNX Runtime 推論セッションを初期化
    session = onnxruntime.InferenceSession(
        str(model_path),
        sess_options=sess_options,
        providers=resolved_providers,
        disabled_optimizers=disabled_optimizers,
    )
    _verify_session_providers(session, resolved_providers, allow_provider_fallback)

    # ONNX の入出力と読みクラスの列数がメタデータ上で一致することを確認
    TsqyomiModel.validate_onnx_contract(session, metadata)

    return TsqyomiModel(
        tokenizer,
        session,
        metadata,
    )


def load_model(
    onnx_providers: Sequence[ONNXProvider] | None = None,
    cache_dir: str | Path | None = None,
    *,
    model_dir: str | Path | None = None,
    allow_provider_fallback: bool = True,
    cpu_num_threads: int | None = None,
    enable_cpu_mem_arena: bool | None = None,
    onnx_session_options: Any | None = None,
) -> None:
    """
    tsqyomi モデルを取得するか、ローカルディレクトリを参照し、プロセス全体へロードする。

    Args:
        onnx_providers (Sequence[ONNXProvider] | None): ONNX Runtime の Execution Provider 順。
            None のときは CUDA が利用可能なら CUDA、続けて CPU を選ぶ。
            空の列は、この呼び出しが実際にモデルをロードする場合に指定の誤りとして ValueError になる (ロード済みのモデルを共有する場合は引数ごと無視する)
        cache_dir (str | Path | None): Hugging Face Hub のキャッシュディレクトリ
        model_dir (str | Path | None): デバッグと固定評価に使うローカルモデルディレクトリ
        allow_provider_fallback (bool): 最優先の Execution Provider がランタイム不備で
            初期化に失敗したとき、後続プロバイダでの継続を許可するか (デフォルト: True)
            CUDAExecutionProvider に厳密に固定したい際は False を指定する
        cpu_num_threads (int | None): ONNX Runtime の演算子内並列スレッド数 (`intra_op_num_threads`)。
            1台のマシンで複数のプロセスを動かすときなどに CPU の使用量を抑えたい場合に指定する。None なら ONNX Runtime の既定に従う
        enable_cpu_mem_arena (bool | None): CPU のメモリアリーナを使うか。
            CPU 推論で多数の入力を処理したときのメモリ使用量の漸増を抑えたい場合は False を指定する。None なら ONNX Runtime の既定に従う
        onnx_session_options (Any | None): セッションの作成に使う `onnxruntime.SessionOptions`。
            None なら既定の設定で新しく作る。`cpu_num_threads` と `enable_cpu_mem_arena` を指定した場合は、渡したオブジェクトの `intra_op_num_threads` と `enable_cpu_mem_arena` を上書きする

    NOTE:
        モデルが既にロード済み、または別スレッドがロード中の場合、
        本呼び出しの `onnx_providers`・`model_dir`・`cpu_num_threads`・`enable_cpu_mem_arena`・`onnx_session_options` は無視され、既存モデルを共有する
        引数の検査も行わないので、既存モデルを共有する呼び出しでは誤った引数でも ValueError にならない

    Raises:
        ValueError: この呼び出しが実際にモデルをロードする場合に、`cpu_num_threads` が 1 未満か、`onnx_providers` が空の列のとき
        ImportError: tsqyomi / ONNX Runtime / huggingface_hub の追加依存が導入されていない場合
        RuntimeError: 指定した Execution Provider が利用できない場合、
            または最優先プロバイダがセッションで有効化されず、`allow_provider_fallback` が False の場合
        FileNotFoundError: `model_dir` に必須アセットがない場合
    """

    global _is_model_loading, _loaded_model

    with _lifecycle_condition:
        # 先行するロードがあれば完了を待ち、同じモデルのダウンロードと初期化を重複させない
        while _is_model_loading is True:
            _lifecycle_condition.wait()
        # ロード済みなら引数を使わずに既存モデルを共有するので、引数の検査もしない
        if _loaded_model is not None:
            return
        # 誤ったスレッド数は、モデルの取得より前に呼び出し元へ返す
        if cpu_num_threads is not None and cpu_num_threads < 1:
            raise ValueError(f"cpu_num_threads must be 1 or greater: {cpu_num_threads}")
        # 空の実行プロバイダ列は、自動選択を意味する None と区別して指定の誤りとし、モデルの取得より前に呼び出し元へ返す
        if onnx_providers is not None and len(onnx_providers) == 0:
            raise ValueError(
                "onnx_providers must not be empty; pass None to select providers automatically"
            )
        _is_model_loading = True

    is_published = False
    try:
        # ローカル配置のモデルも Hub 配布のモデルも同じ ONNX 検証を行う
        if model_dir is not None:
            directory = Path(model_dir)
            model_path = directory / "model.onnx"
            tokenizer_path = directory / "tokenizer.json"
            metadata_path = directory / "metadata.json"
            for asset_path in (model_path, tokenizer_path, metadata_path):
                if asset_path.is_file() is False:
                    raise FileNotFoundError(f"tsqyomi model asset does not exist: {asset_path}")

            # ローカル配置のモデルファイルからモデルをロードする
            loaded_model = _load_model_from_paths(
                model_path,
                tokenizer_path,
                metadata_path,
                onnx_providers,
                allow_provider_fallback,
                cpu_num_threads=cpu_num_threads,
                enable_cpu_mem_arena=enable_cpu_mem_arena,
                onnx_session_options=onnx_session_options,
            )
        else:
            # オプションの依存関係である huggingface_hub を遅延インポート
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as ex:
                raise ImportError(
                    "tsqyomi requires optional dependencies; install `pyopenjtalk-plus[tsqyomi]`"
                ) from ex

            # モデル・トークナイザー・メタデータの3ファイルを同じリビジョンから取得する
            downloaded_assets = {
                asset_name: Path(
                    hf_hub_download(
                        repo_id=_MODEL_REPOSITORY,
                        filename=filename,
                        revision=_MODEL_REVISION,
                        cache_dir=None if cache_dir is None else str(cache_dir),
                    )
                )
                for asset_name, filename in _MODEL_FILES.items()
            }

            # ダウンロード済みのモデルファイルからモデルをロードする
            loaded_model = _load_model_from_paths(
                downloaded_assets["model"],
                downloaded_assets["tokenizer"],
                downloaded_assets["metadata"],
                onnx_providers,
                allow_provider_fallback,
                cpu_num_threads=cpu_num_threads,
                enable_cpu_mem_arena=enable_cpu_mem_arena,
                onnx_session_options=onnx_session_options,
            )
        # 高価な初期化を終えたモデルだけを短いロック区間で公開する
        with _lifecycle_condition:
            _loaded_model = loaded_model
            _is_model_loading = False
            is_published = True
            _lifecycle_condition.notify_all()
    except BaseException:
        # 公開前の失敗やロック取得中の中断でも待機中のロード呼び出しを解放し、次の呼び出しが再試行できる状態へ戻す
        if is_published is False:
            with _lifecycle_condition:
                _is_model_loading = False
                _lifecycle_condition.notify_all()
        raise


def unload_model() -> None:
    """
    プロセス全体の tsqyomi モデル参照を解除する。
    モデルのロード中は完了まで待機するため、Hugging Face からのダウンロードを含む場合は数分間ブロックする可能性がある。
    `get_loaded_model()` の戻り値や進行中の推論が参照を保持している場合、
    ONNX セッションと GPU リソースはそれらの参照が全て破棄された後に解放される。
    """

    global _loaded_model

    with _lifecycle_condition:
        # 進行中のロード直後に unload_model() が返れば未ロード状態となる
        while _is_model_loading is True:
            _lifecycle_condition.wait()
        _loaded_model = None


def is_model_loaded() -> bool:
    """
    tsqyomi モデルがロード済みか返す。

    Returns:
        bool: モデルがロード済みなら True
    """

    with _lifecycle_lock:
        return _loaded_model is not None


def get_loaded_model() -> TsqyomiModel:
    """
    開始済み推論が保持できるロード済みモデル参照を返す。

    Returns:
        TsqyomiModel: 現在ロードされているモデル

    Raises:
        RuntimeError: モデルが明示的にロードされていない場合
    """

    # ロック内で参照だけを取得し、開始済み推論は unload_model() 後も同じモデルを保持する
    with _lifecycle_lock:
        if _loaded_model is None:
            raise RuntimeError(
                "tsqyomi model is not loaded; call pyopenjtalk.tsqyomi.load_model() first"
            )
        return _loaded_model
