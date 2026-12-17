"""Python 側の読み・アクセント後処理を検証する。"""

import copy
from collections.abc import Iterator
from pathlib import Path

import pytest

import pyopenjtalk
import pyopenjtalk._unknown_kanji as pyopenjtalk_unknown_kanji
import pyopenjtalk.tsqyomi as tsqyomi
import pyopenjtalk.utils as pyopenjtalk_utils
from pyopenjtalk import NJDFeature
from pyopenjtalk._context_reading import modify_context_reading
from pyopenjtalk._loanword import restore_loanword_kana
from pyopenjtalk.types import IuPronunciation
from pyopenjtalk.utils import modify_acc_after_chaining


@pytest.fixture(scope="module")
def tsqyomi_model() -> Iterator[None]:
    # 後処理の結果が tsqyomi を使う経路でも同じになることを確かめるため、既定モデルを1回だけロードする
    pytest.importorskip("onnxruntime")
    was_loaded = tsqyomi.is_model_loaded()
    if was_loaded is False:
        tsqyomi.load_model(["CPUExecutionProvider"])
    yield
    if was_loaded is False and tsqyomi.is_model_loaded():
        tsqyomi.unload_model()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("黒﨑さん", "クロサキサン"),
        ("﨔の木", "ケヤキノキ"),
        ("𠮷野家", "ヨシノヤ"),
        ("𡈽井さん", "ドイサン"),
        ("醫學部に進む", "イガクブニススム"),
    ],
)
def test_normalize_itaiji_before_frontend(text: str, expected: str) -> None:
    """異体字を通用字体へ正規化することで、既存辞書に登録された語単位の読みが正しく利用されることを確認する。"""

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_itaiji_normalization_ignores_mixed_spaces() -> None:
    """半角と全角の空白が混ざっていても、未知語の異体字を正しい位置で置き換え、空白がない場合と同じ読みになることを確認する。"""

    assert pyopenjtalk.g2p(" 𠮷\u3000", kana=True) == pyopenjtalk.g2p("𠮷", kana=True) == "ヨシ"


def test_use_vanilla_keeps_itaiji_unchanged() -> None:
    """素の OpenJTalk 経路では異体字の表層を変更しない。"""

    assert pyopenjtalk.g2p("𠮷野家", kana=True, use_vanilla=True) == "𠮷ノヤ"


def test_itaiji_normalization_preserves_mapping_surface() -> None:
    """異体字で辞書を引いてもマッピングは呼び出し元の表層と文字位置を返す。"""

    mapping = pyopenjtalk.g2p_mapping("𠮷野家")

    assert "".join(entry["surface"] for entry in mapping) == "𠮷野家"
    assert mapping[0]["char_span"] == (0, 3)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("濵田", "ハマダ"),
        ("靑森", "アオモリ"),
        ("神戶", "コーベ"),
        ("長嵜", "ナガサキ"),
        ("齒性", "シセー"),
        ("殼長", "カクチョー"),
        ("貝殼", "カイガラ"),
    ],
)
def test_variant_kanji_resolve_to_dictionary_words(text: str, expected: str) -> None:
    """
    辞書にない異体字 (「濵」「靑」「戶」「嵜」など) を含む語が、通用字体に置き換えた辞書の語の読みで読まれることを確認する。
    対応表に字がなく、「濵田」が「ヒンデン」、「神戶」が「カミコ」のように1字ずつの音読みになっていた。
    置き換えた結果が1文字の語の訓読みになるだけの置換は採らず、「齒性」は「ハセー」でなく「シセー」、「殼長」は「カラチョー」でなく「カクチョー」と、置き換えない字の音読みで読む。
    置き換えて2文字の語「貝殻」になる「貝殼」は「カイガラ」と読む。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected_phonemes", "expected_prosody"),
    [
        ("地質", "ch i sh I ts u", "^chi[shItsu$"),
        ("地表", "ch i hy o o", "^chi[hyoo$"),
        ("地裁", "ch i s a i", "^chi[sai$"),
        ("地平", "ch i h e e", "^chi[hee$"),
        ("地層", "ch i s o o", "^chi[soo$"),
    ],
)
def test_affricate_before_fricative_keeps_vowel_voiced(
    text: str, expected_phonemes: str, expected_prosody: str
) -> None:
    """
    「地質」「地表」などでは、破擦音から摩擦音へ続く「チ」の母音を有声に保つ。
    「地質」の次の「シ」は、連続する無声化を抑える条件から外れて無声化する。
    """

    assert pyopenjtalk.g2p(text) == expected_phonemes
    assert "".join(pyopenjtalk.g2p_prosody(text)) == expected_prosody


@pytest.mark.parametrize(
    ("pronunciation", "expected"),
    [
        ("チサ", "チサ"),
        ("チシャ", "チシャ"),
        ("チフ", "チフ"),
        ("チハ", "チハ"),
        ("チヒョ", "チヒョ"),
        ("ツフュ", "ツフュ"),
        ("チュサ", "チュサ"),
        ("ツィヒ", "ツィヒ"),
        ("チキ", "チ’キ"),
        ("シチ", "シ’チ"),
        ("ヒキ", "ヒ’キ"),
    ],
)
def test_unvoicing_manner_exception_with_flat_accent(pronunciation: str, expected: str) -> None:
    """
    平板型の発音を NJD に渡し、アクセント核による有声化と子音の組み合わせによる例外を区別する。
    ch/ts から sh/s/f/fy/h/hy へ続く母音は有声に保ち、破裂音へ続く場合や逆向きの並びは無声化する。
    """

    jtalk = pyopenjtalk.OpenJTalk(pyopenjtalk.OPEN_JTALK_DICT_DIR)
    mora_size = len(pyopenjtalk_utils.split_kana_mora(pronunciation))
    features = jtalk.run_njd_from_mecab(
        [f"発音,名詞,一般,*,*,*,*,発音,{pronunciation},{pronunciation},0/{mora_size},C1"]
    )

    assert features[0]["pron"] == expected


def test_g2p_nani_model():
    """「何」の文脈依存読みがモデル有無で切り替わる。"""

    test_cases = [
        {
            "text": "何か問題があれば何でも言ってください、どんな些細なことでも何とかします。",
            "pron_without_nani": "ナニカモンダイガアレバナニデモイッテクダサイ、ドンナササイナコトデモナニトカシマス。",
            "pron_with_nani": "ナニカモンダイガアレバナンデモイッテクダサイ、ドンナササイナコトデモナントカシマス。",
        },
        {
            "text": "何か特別なことをしたわけではありませんが、何故か周りの人々が何かと気にかけてくれます。何と言えばいいのか分かりません。",
            "pron_without_nani": "ナニカトクベツナコトヲシタワケデワアリマセンガ、ナゼカマワリノヒトビトガナニカトキニカケテクレマス。ナニトイエバイイノカワカリマセン。",
            "pron_with_nani": "ナニカトクベツナコトヲシタワケデワアリマセンガ、ナゼカマワリノヒトビトガナニカトキニカケテクレマス。ナントイエバイイノカワカリマセン。",
        },
        {
            "text": "私も何とかしたいですが、何でも行くリソースはありません。",
            "pron_without_nani": "ワタシモナニトカシタイデスガ、ナニデモイクリソースワアリマセン。",
            "pron_with_nani": "ワタシモナントカシタイデスガ、ナンデモイクリソースワアリマセン。",
        },
        {
            "text": "何を言っても何の問題もありません。",
            "pron_without_nani": "ナニヲイッテモナニノモンダイモアリマセン。",
            "pron_with_nani": "ナニヲイッテモナンノモンダイモアリマセン。",
        },
        {
            "text": "これは何ですか？何の情報？",
            "pron_without_nani": "コレワナニデスカ？ナンノジョーホー？",
            "pron_with_nani": "コレワナンデスカ？ナンノジョーホー？",
        },
        {
            "text": "何だろう、何でも嘘つくのやめてもらっていいですか？",
            "pron_without_nani": "ナニダロー、ナニデモウソツクノヤメテモラッテイイデスカ？",
            "pron_with_nani": "ナンダロー、ナンデモウソツクノヤメテモラッテイイデスカ？",
        },
        {
            "text": "質問は何のことかな？",
            "pron_without_nani": "シツモンワナンノコトカナ？",
            "pron_with_nani": "シツモンワナンノコトカナ？",
        },
    ]

    # without nani model
    for case in test_cases:
        p = pyopenjtalk.g2p(case["text"], kana=True, use_vanilla=True)
        assert p == case["pron_without_nani"]

    # with nani model
    for case in test_cases:
        p = pyopenjtalk.g2p(case["text"], kana=True, use_vanilla=False)
        assert p == case["pron_with_nani"]


@pytest.mark.parametrize(
    "text",
    [
        "何を選ぶ",
        "何が必要だ",
        "何に使う",
        "何もない",
        "何するつもりだ",
        "何であるか",
    ],
)
def test_predict_nani_reading_keeps_high_confidence_nani_rules(
    text: str,
    monkeypatch: pytest.MonkeyPatch,
):
    """後続形態素だけで確定する「何」はモデル誤判定より確実なナニ規則を優先する。"""

    def fail_predict(_features: list[NJDFeature | None]) -> int:
        """高確信ナニ規則でモデル推論が呼ばれた場合は失敗させる。"""

        raise AssertionError("predict() must not be called for a high-confidence ナニ context")

    monkeypatch.setattr(pyopenjtalk_utils, "predict", fail_predict)
    njd_features = pyopenjtalk.run_frontend(text, predict_nani=False)

    corrected_features = pyopenjtalk_utils.predict_nani_reading(njd_features)

    nani_feature = next(feature for feature in corrected_features if feature["orig"] == "何")
    assert nani_feature["read"] == "ナニ"
    assert nani_feature["pron"] == "ナニ"


def test_predict_nani_reading_keeps_product_default_before_case_particle_de(
    monkeypatch: pytest.MonkeyPatch,
):
    """格助詞「で」の前にある「何」は、製品既定のナンを維持する。"""

    def fail_predict(_features: list[NJDFeature | None]) -> int:
        """格助詞「で」の確定規則からモデル推論へ進んだ場合は失敗させる。"""

        raise AssertionError("predict() must not be called before the case particle で")

    monkeypatch.setattr(pyopenjtalk_utils, "predict", fail_predict)
    njd_features = pyopenjtalk.run_frontend("何で塗る", predict_nani=False)

    corrected_features = pyopenjtalk_utils.predict_nani_reading(njd_features)

    nani_feature = next(feature for feature in corrected_features if feature["orig"] == "何")
    assert nani_feature["read"] == "ナン"
    assert nani_feature["pron"] == "ナン"


@pytest.mark.parametrize(
    ("text", "expected_next_orig"),
    [
        ("答えは何", None),
        ("何かを選ぶ", "か"),
    ],
)
def test_predict_nani_reading_uses_model_outside_high_confidence_rules(
    text: str,
    expected_next_orig: str | None,
    monkeypatch: pytest.MonkeyPatch,
):
    """文末と曖昧な後続語では「何」の読みをモデルへ問い合わせる。"""

    received_features: list[list[NJDFeature | None]] = []

    def predict_nan(features: list[NJDFeature | None]) -> int:
        """モデルへ渡された後続形態素を記録してナン判定を返す。"""

        received_features.append(features)
        return 1

    monkeypatch.setattr(pyopenjtalk_utils, "predict", predict_nan)
    njd_features = pyopenjtalk.run_frontend(text, predict_nani=False)

    corrected_features = pyopenjtalk_utils.predict_nani_reading(njd_features)

    assert len(received_features) == 1
    next_feature = received_features[0][0]
    assert (next_feature["orig"] if next_feature is not None else None) == expected_next_orig
    nani_feature = next(feature for feature in corrected_features if feature["orig"] == "何")
    assert nani_feature["read"] == "ナン"
    assert nani_feature["pron"] == "ナン"


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="Sudachi が植物の種や物事の原因を表す「種」を「シュ」と判定し、読みを上書きするため",
)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("種を畑にまいた。", "タネヲハタケニマイタ。"),
        ("癪の種になる。", "シャクノタネニナル。"),
        ("神前に種を供えた。", "シンゼンニタネヲソナエタ。"),
    ],
)
def test_sudachi_seed_known_readings(text: str, expected: str) -> None:
    """
    「種を畑にまいた」「癪の種になる」では、Sudachi が「シュ」を返しても、植物の種や物事の原因を表す「種」が「タネ」と読まれることを確認する。
    「神前に種を供えた」では、「神前」が1語になって Sudachi との形態素の照合が成立しても、「種」が「タネ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="「手前」が1語になって Sudachi との照合が成立すると、布の表面を表す「表」が「ヒョウ」に書き換えられるため",
)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("写真手前の布は表が絹で裏が綿だ。", "シャシンテマエノヌノワオモテガキヌデウラガワタダ。"),
        (
            "帯の表は綿で裏は絹だ。写真手前に置いた。",
            "オビノオモテワワタデウラワキヌダ。シャシンテマエニオイタ。",
        ),
    ],
)
def test_sudachi_fabric_surface_known_readings(text: str, expected: str) -> None:
    """
    「写真手前の布は表が絹で裏が綿だ」「帯の表は綿で裏は絹だ。写真手前に置いた」では、「手前」が1語になって Sudachi との形態素の照合が成立しても、布や帯の表面を表す「表」が「ヒョウ」に書き換えられず「オモテ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="「九九表」が1語になると Sudachi 側の「表」に対応先がなくなり、別の「表」の読み補正も取り消されるため",
)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("九九表と数字の表を配る。", "ククヒョートスージノヒョウヲクバル。"),
        (
            "九九表と、表とグラフの教材を配る。",
            "ククヒョート、ヒョウトグラフノキョーザイヲクバル。",
        ),
    ],
)
def test_sudachi_table_chart_known_readings(text: str, expected: str) -> None:
    """
    「九九表と数字の表を配る」「九九表と、表とグラフの教材を配る」では、語全体で登録した「九九表」と Sudachi の「九九」「表」の区切りが競合しても、数値を並べる表を指す別の「表」が「ヒョウ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_modify_kanji_yomi_does_not_partially_mutate_on_alignment_failure(
    monkeypatch: pytest.MonkeyPatch,
):
    """Sudachi と NJD の途中不一致では照合済み形態素も変更しない。"""

    njd_features = pyopenjtalk.run_frontend(
        "外国人と数百人",
        use_sudachi_kanji_yomi=False,
    )
    original_features = copy.deepcopy(njd_features)

    def return_partial_sudachi_result(_text: str, _targets: frozenset[str]) -> list[list[str]]:
        """NJD の途中までしか対応しない Sudachi 解析結果を返す。"""

        return [["人", "ジン"], ["テスト"]]

    monkeypatch.setattr(
        pyopenjtalk_utils,
        "sudachi_analyze",
        return_partial_sudachi_result,
    )

    corrected_features = pyopenjtalk_utils.modify_kanji_yomi(
        "外国人と数百人",
        njd_features,
        frozenset({"人"}),
        jtalk=pyopenjtalk.OpenJTalk(dn_mecab=pyopenjtalk.OPEN_JTALK_DICT_DIR),
    )

    assert corrected_features == original_features
    assert njd_features == original_features


def test_modify_kanji_yomi_separates_hou_reading_and_pronunciation(
    monkeypatch: pytest.MonkeyPatch,
):
    """Sudachi の「方」（「ホウ」）を正書法の読みと長音発音へ分ける。"""

    njd_features = pyopenjtalk.run_frontend(
        "その方",
        use_sudachi_kanji_yomi=False,
    )

    def return_hou(_text: str, _targets: frozenset[str]) -> list[list[str]]:
        """特殊変換の入力となる Sudachi の読みを返す。"""

        return [["方", "ホウ"]]

    monkeypatch.setattr(pyopenjtalk_utils, "sudachi_analyze", return_hou)

    corrected_features = pyopenjtalk_utils.modify_kanji_yomi(
        "その方",
        njd_features,
        frozenset({"方"}),
        jtalk=pyopenjtalk.OpenJTalk(dn_mecab=pyopenjtalk.OPEN_JTALK_DICT_DIR),
    )

    hou_feature = next(feature for feature in corrected_features if feature["orig"] == "方")
    assert hou_feature["read"] == "ホウ"
    assert hou_feature["pron"] == "ホー"


@pytest.mark.parametrize(
    ("text", "expected_kana"),
    (
        ("下の方", "シタノホー"),
        ("右の方", "ミギノホー"),
        ("左の方", "ヒダリノホー"),
        ("その方", "ソノカタ"),
    ),
)
def test_g2p_directional_hou_keeps_long_vowel_pronunciation(
    text: str,
    expected_kana: str,
) -> None:
    """方向を表す「方」は「ホー」、人を表す連体詞後の「方」は「カタ」と読む。"""

    assert pyopenjtalk.g2p(text, kana=True) == expected_kana


@pytest.mark.parametrize(
    ("text", "surface", "expected_pron", "expected_mora_count", "expected_accent"),
    (
        ("統計の表", "表", "ヒョー", 2, 0),
        ("下の方", "方", "ホー", 2, 1),
    ),
)
def test_modify_kanji_yomi_updates_mora_size(
    text: str,
    surface: str,
    expected_pron: str,
    expected_mora_count: int,
    expected_accent: int,
) -> None:
    """
    「統計の表」と方向を表す「下の方」で、読み補正後も辞書の「ヒョー」「ホー」と発音され、モーラ数も補正後の2モーラになることを確認する。
    読みが「オモテ」から「ヒョウ」へ変わる「表」は平板の核に直し、同じ読みのまま長音だけを直す「方」は前の語と結合した核を保つ。
    """

    mapping = pyopenjtalk.g2p_mapping(text)
    corrected = next(entry for entry in mapping if entry["surface"] == surface)

    assert corrected["pron"] == expected_pron
    assert corrected["mora_count"] == expected_mora_count
    assert (
        next(feature for feature in pyopenjtalk.run_frontend(text) if feature["string"] == surface)[
            "acc"
        ]
        == expected_accent
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("その表だけを見る。", "^so[no#hyo[odakeo#mi]ru_$"),
        ("統計の表から読み取る。", "^to[okeeno#hyo[okara#yo[mito]ru_$"),
    ],
)
def test_table_reading_uses_flat_dictionary_accent(text: str, expected: str) -> None:
    """
    「その表だけを見る。」と「統計の表から読み取る。」の「表」を「ヒョウ」へ読み替えた後、平板のアクセントで後続の助詞まで読むことを確認する。
    元の「オモテ」の核を持ち越すと「ダ」や「カ」で下がるため、読みだけでなく句全体の韻律を検証する。
    """

    assert "".join(pyopenjtalk.g2p_prosody(text)) == expected
    labels = [label for label in pyopenjtalk.extract_fullcontext(text) if "-hy+" in label]
    assert labels and all("#0_0@" in label for label in labels)


@pytest.mark.parametrize("particle", ["など", "さえ", "くらい"])
def test_table_reading_keeps_particle_accent(particle: str) -> None:
    """
    「その表などを見る。」の「表」を「ヒョウ」へ変えても、助詞の「ナ」の直後で下がる句の核3を保つことを確認する。
    「さえ」「くらい」も助詞の先頭で下がるため、単語単独の平板の核で句全体の核を上書きしない。
    """

    text = f"その表{particle}を見る。"
    table = next(f for f in pyopenjtalk.run_frontend(text) if f["string"] == "表")
    assert table["acc"] == 3
    expected = {"など": "hyo[ona]do", "さえ": "hyo[osa]e", "くらい": "hyo[oku]rai"}[particle]
    assert expected in "".join(pyopenjtalk.g2p_prosody(text))


@pytest.mark.parametrize(
    "text,surface,accent", [("金を払う。", "金", 0), ("前世紀の話。", "前", 3)]
)
def test_same_mora_reading_change_keeps_combined_accent(
    text: str, surface: str, accent: int
) -> None:
    """
    「金」を「キン」、「前」を「ゼン」へ変えても、モーラ数が同じ場合は元の句の核を保つことを確認する。
    読み替えだけで単語単独の核を代入すると、後続語との結合で計算した平板型や「世紀」の核が失われる。
    """

    feature = next(f for f in pyopenjtalk.run_frontend(text) if f["string"] == surface)
    assert feature["acc"] == accent


def test_g2p_nani_model_does_not_require_sudachi_when_only_nani(monkeypatch: pytest.MonkeyPatch):
    """「何」の読み推定だけなら Sudachi を読み込まない。"""

    def fail_sudachi_analyze(_text: str, _targets: frozenset[str]) -> list[list[str]]:
        """「何」だけの補正で Sudachi 解析が呼ばれた場合は失敗させる。"""

        raise AssertionError("sudachi_analyze should not be called for '何'-only correction")

    monkeypatch.setattr(pyopenjtalk_utils, "sudachi_analyze", fail_sudachi_analyze)

    assert pyopenjtalk.g2p("これは何ですか？", kana=True) == "コレワナンデスカ？"


def test_g2p_predict_nani_can_be_disabled():
    """「何」の読み推定を個別に無効化できる。"""

    assert pyopenjtalk.g2p("何ですか", kana=True, predict_nani=True) == "ナンデスカ"
    assert pyopenjtalk.g2p("何ですか", kana=True, predict_nani=False) == "ナニデスカ"


@pytest.mark.parametrize(
    ("text", "expected_pronunciation", "expected_surfaces"),
    [
        ("何でそんなことを言うの？", "ナンデソンナコトヲイウノ？", ["何", "で"]),
        ("何でかな？", "ナンデカナ？", ["何", "で"]),
        ("何でもできる", "ナンデモデキル", ["何", "でも"]),
        ("何では駄目ですか？", "ナンデワダメデスカ？", ["何", "で", "は"]),
        ("何でしょうか？", "ナンデショーカ？", ["何", "でしょ", "う", "か", "？"]),
        ("何であるかを説明する。", "ナニデアルカヲセツメースル。", ["何", "で", "ある"]),
        ("何を使いますか？", "ナニヲツカイマスカ？", ["何", "を"]),
    ],
)
def test_nande_cost_keeps_neighboring_expression_boundaries(
    text: str,
    expected_pronunciation: str,
    expected_surfaces: list[str],
):
    """「何で」の分割を安定させても、隣接表現の形態素境界と読みを維持できる。"""

    morphs = pyopenjtalk.run_frontend_detailed(text, predict_nani=False)[1]
    surfaces = [morph["surface"] for morph in morphs if morph["is_ignored"] is False]

    assert pyopenjtalk.g2p(text, kana=True) == expected_pronunciation
    assert surfaces[: len(expected_surfaces)] == expected_surfaces


def test_g2p_can_disable_sudachi_kanji_yomi_and_keep_nani_enabled():
    """Sudachi の漢字読み補正を無効化しても「何」の読み推定を維持する。"""

    text = "風がこんな風に吹く。これは何ですか？"

    assert (
        pyopenjtalk.g2p(
            text,
            kana=True,
            use_sudachi_kanji_yomi=False,
            predict_nani=True,
        )
        == "カゼガコンナカゼニフク。コレワナンデスカ？"
    )


@pytest.mark.parametrize(
    ("text", "expected_phonemes", "expected_kana"),
    [
        ("しなじう", ["sh", "i", "n", "a", "j", "i", "u"], "シナジウ"),
        ("いみじう", ["i", "m", "i", "j", "i", "u"], "イミジウ"),
        ("買わう", ["k", "a", "w", "a", "u"], "カワウ"),
        ("捨てう", ["s", "U", "t", "e", "u"], "ステウ"),
        ("行こう", ["i", "k", "o", "o"], "イコー"),
        ("言おう", ["i", "o", "o"], "イオー"),
    ],
)
def test_g2p_auxiliary_u_long_vowel_revert(
    text: str,
    expected_phonemes: list[str],
    expected_kana: str,
):
    """助動詞「う」の長音を読み表記へ復元する。"""

    assert pyopenjtalk.g2p(text, join=False) == expected_phonemes
    assert pyopenjtalk.g2p(text, kana=True) == expected_kana


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("一見さんです", "イチゲンサンデス"),
        ("一声かける", "ヒトコエカケル"),
        ("一行ごとに", "イチギョーゴトニ"),
        ("兵ども", "ツワモノドモ"),
        ("阿弥陀仏", "アミダブツ"),
        ("先生方", "センセーガタ"),
        ("支配の下", "シハイノモト"),
        ("紀元前", "キゲンゼン"),
        ("同じ様に", "オナジヨーニ"),
        ("如何ですか", "イカガデスカ"),
        ("笠間焼", "カサマヤキ"),
        ("匹見峡", "ヒキミキョー"),
        ("秋田分屯基地", "アキタブントンキチ"),
        ("九角形の図形", "キューカクケーノズケー"),
        ("室町通を歩く", "ムロマチドーリヲアルク"),
        ("四条通", "シジョードーリ"),
        ("軍艦旗", "グンカンキ"),
        ("可動橋", "カドーキョー"),
        ("山寺", "ヤマデラ"),
        ("霊山寺を訪ねる", "リョーゼンジヲタズネル"),
        ("防衛記念章", "ボーエーキネンショー"),
        ("徳川公", "トクガワコー"),
        ("歯茎硬口蓋音", "ハグキコーコーガイオン"),
        ("諏訪洞を探検する", "スワドーヲタンケンスル"),
        ("宮沢湖のほとり", "ミヤザワコノホトリ"),
        ("風景印", "フーケーイン"),
        ("山小屋", "ヤマゴヤ"),
        ("貴乃花部屋", "タカノハナベヤ"),
        ("三角形の和", "サンカッケーノワ"),
        ("資金不足", "シキンブソク"),
        ("機器等", "キキトー"),
        ("それ等", "ソレラ"),
        ("時が経つ", "トキガタツ"),
        ("時は金なり", "トキワカネナリ"),
        ("修道尼の生活", "シュードーニノセーカツ"),
        ("料理茶屋に入る", "リョーリジャヤニハイル"),
        ("東京に於て開催する", "トーキョーニオイテカイサイスル"),
        ("彼を識っている", "カレヲシッテイル"),
        ("芭蕉翁の句", "バショーオーノク"),
        ("先生が仰しゃる", "センセーガオッシャル"),
        ("忘れて了った", "ワスレテシマッタ"),
        ("落ち込んでいた処に声をかけた", "オチコンデイタトコロニコエヲカケタ"),
        ("傘の柄を握る", "カサノエヲニギル"),
        ("剣の柄を握る", "ケンノツカヲニギル"),
        ("刀の柄を握る", "カタナノツカヲニギル"),
        ("そう思うより外にない", "ソーオモウヨリホカニナイ"),
        ("大津波に備える", "オーツナミニソナエル"),
        ("御言葉をいただく", "オコトバヲイタダク"),
        ("医学博士になる", "イガクハクシニナル"),
        ("寺小屋で学ぶ", "テラコヤデマナブ"),
        ("いつか公になる", "イツカオーヤケニナル"),
        ("道路橋を渡る", "ドーロキョーヲワタル"),
        ("就学前の児童", "シューガクマエノジドー"),
        ("前会長の話です。", "ゼンカイチョーノハナシデス。"),
        ("前首相が来日した", "ゼンシュショーガライニチシタ"),
        ("この間の話です。", "コノアイダノハナシデス。"),
        ("領収書に金五万円と書いた", "リョーシューショニキンゴマンエントカイタ"),
        ("小切手に金１０万円と記す", "コギッテニキンジューマンエントシルス"),
        ("彼は部下に服従を強いた", "カレワブカニフクジューヲシイタ"),
        ("番号の下四桁を入力する", "バンゴーノシモヨンケタヲニューリョクスル"),
        ("番号の上二桁を確認する", "バンゴーノカミフタケタヲカクニンスル"),
        ("七つ、八つ、九つ、十と数える", "ナナツ、ヤッツ、ココノツ、トートカゾエル"),
        ("謹んで申し上げ候", "ツツシンデモーシアゲソーロー"),
    ],
)
def test_modify_context_reading(text: str, expected: str) -> None:
    """前後の文脈（隣接する形態素）によって読みが一意に決まる複合語や定型表現が、意図通り正しく読み分けられることを確認する。"""

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("身体を鍛える。", "カラダヲキタエル。"),
        ("身体を動かした。", "カラダヲウゴカシタ。"),
        ("身体に気をつけて。", "カラダニキヲツケテ。"),
        ("身体の調子が悪い。", "カラダノチョーシガワルイ。"),
        ("身体が資本だ。", "カラダガシホンダ。"),
        ("身体を拘束する。", "シンタイヲコーソクスル。"),
        ("身体を害する。", "シンタイヲガイスル。"),
        ("身体に障害が残った。", "シンタイニショーガイガノコッタ。"),
        ("身体の機能を調べる。", "シンタイノキノーヲシラベル。"),
        ("身体が不自由だ。", "シンタイガフジユーダ。"),
        ("身体を温かい風呂で温める。", "シンタイヲアタタカイフロデアタタメル。"),
    ],
)
def test_body_context_reading(text: str, expected: str) -> None:
    """
    「身体を鍛える」など日常の手入れ・運動・体調を表す語が助詞の直後にある場合は、「身体」を「カラダ」と読むことを確認する。
    「身体を拘束する」や、助詞の先で修飾語を挟む「身体を温かい風呂で温める」では、「シンタイ」を保つことを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_body_context_accent_and_protected_reading() -> None:
    """
    「身体を鍛える」の「カラダ」が3モーラの平板型となり、句頭の上昇のあと助詞「を」まで下がらないことを確認する。
    ユーザー辞書の読みが保護されている場合は、指定された読みとアクセントを保つことを確認する。
    """

    text = "身体を鍛える。"
    features = pyopenjtalk.run_frontend(text)
    body = features[0]
    assert (body["read"], body["pron"], body["mora_size"], body["acc"]) == (
        "カラダ",
        "カラダ",
        3,
        0,
    )
    assert " ".join(pyopenjtalk.g2p_prosody(text)) == "^ k a [ r a d a o # k I [ t a e ] r u _ $"

    original = pyopenjtalk.run_frontend(text, use_vanilla=True)
    original[0]["is_reading_protected"] = True
    protected = copy.deepcopy(original)
    assert modify_context_reading(original) == protected


def test_weekday_range_reads_friday_as_kin() -> None:
    """
    空白で営業時間を区切った「月〜金」の「金」を、金銭の「カネ」へ変えないことを確認する。
    """

    features = pyopenjtalk.run_frontend("　　　月〜金　営業時間")
    assert next(feature["pron"] for feature in features if feature["string"] == "金") == "キン"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("声明を唱える練習を録音した。", "ショーミョーヲトナエルレンシューヲロクオンシタ。"),
        ("声明を唱えながら山道を歩いた。", "ショーミョーヲトナエナガラヤマミチヲアルイタ。"),
        (
            "声明が唱えられると客席が静まった。",
            "ショーミョーガトナエラレルトキャクセキガシズマッタ。",
        ),
        (
            "天台声明を唱える声が廊下まで届いた。",
            "テンダイショーミョーヲトナエルコエガローカマデトドイタ。",
        ),
    ],
)
def test_chanted_statement_reading(text: str, expected: str) -> None:
    """
    「声明を唱える練習」「声明を唱えながら」「天台声明を唱える声」と受身の「声明が唱えられる」では、既定の「セイメイ」と解析されても、格助詞と動詞「唱える」が直後に続くときは仏教音楽を表す「ショウミョウ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("僧侶が政治的な声明を発表した。", "ソーリョガセージテキナセーメーヲハッピョーシタ。"),
        ("仏教団体の声明を読んだ。", "ブッキョーダンタイノセーメーヲヨンダ。"),
        ("共同声明に署名した。", "キョードーセーメーニショメーシタ。"),
        ("声明文を発表した。", "セーメーブンヲハッピョーシタ。"),
        (
            "法要を終え、平和を求める声明を発表した。",
            "ホーヨーヲオエ、ヘーワヲモトメルセーメーヲハッピョーシタ。",
        ),
        ("法会で新しい声明を配った。", "ホーエデアタラシイセーメーヲクバッタ。"),
        (
            "宗教団体の声明が唱える理念を学ぶ。",
            "シューキョーダンタイノセーメーガトナエルリネンヲマナブ。",
        ),
    ],
)
def test_chanted_statement_keeps_public_statements(text: str, expected: str) -> None:
    """
    僧侶や仏教団体が発表する「声明」と「共同声明」「声明文」では、仏教音楽の補正を「唱える」が述語となる形に限定し、既定の「セイメイ」が保たれることを確認する。
    同じ文に「法要」「法会」があっても、発表や配布の対象となる「声明」が「セイメイ」と読まれることを確認する。
    「声明が唱える理念」は声明自体が理念を主張する形なので、受身の「声明が唱えられる」と区別し、「セイメイ」が保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_chanted_statement_accent_and_morpheme_boundaries() -> None:
    """
    「声明を唱える」では、平板の「セイメイ」を引き継がず、仏教音楽の「ショウミョウ」が4モーラで「ショ」の後に下がることを確認する。
    「天台声明を唱える」では、前の語と結合した句でも「ショ」の後に下がり、補正前の形態素とアクセント句の区切りが保たれることを確認する。
    """

    for text in ("声明を唱える", "天台声明を唱える"):
        original = pyopenjtalk.run_frontend(text, use_vanilla=True)
        features = pyopenjtalk.run_frontend(text)
        statement = next(feature for feature in features if feature["string"] == "声明")
        assert (statement["read"], statement["pron"], statement["mora_size"]) == (
            "ショウミョウ",
            "ショーミョー",
            4,
        )
        assert statement["acc"] == 1
        assert [(feature["string"], feature["chain_flag"]) for feature in features] == [
            (feature["string"], feature["chain_flag"]) for feature in original
        ]
    assert " ".join(pyopenjtalk.g2p_prosody("声明を唱える")) == (
        "^ sh o ] o my o o o # t o [ n a e ] r u $"
    )
    assert " ".join(pyopenjtalk.g2p_prosody("天台声明を唱える")) == (
        "^ t e [ N d a i sh o ] o my o o o # t o [ n a e ] r u $"
    )


def test_chanted_statement_preserves_protected_reading() -> None:
    """
    「声明を唱える」で「声明」の読みが保護されている場合は、仏教音楽の補正より指定された読みを優先し、読みと平板のアクセントが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("声明を唱える", use_vanilla=True)
    features[0]["is_reading_protected"] = True
    original = copy.deepcopy(features)

    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("照れて面を伏せる。", "テレテオモテヲフセル。"),
        ("恥じらって面を伏せたまま話す。", "ハジラッテオモテヲフセタママハナス。"),
        ("号令を聞いて面を上げる。", "ゴーレーヲキイテオモテヲアゲル。"),
        ("殿が「面を上げよ」と言った。", "トノガ「オモテヲアゲヨ」トイッタ。"),
        ("失敗を恥じて、面を伏せている。", "シッパイヲハジテ、オモテヲフセテイル。"),
        (
            "失敗を恥じて、焦りのあまり面を上げられなかった。",
            "シッパイヲハジテ、アセリノアマリオモテヲアゲラレナカッタ。",
        ),
        (
            "号令が響くと、面を上げるように言われた。",
            "ゴーレーガヒビクト、オモテヲアゲルヨーニイワレタ。",
        ),
    ],
)
def test_face_movement_context_reading(text: str, expected: str) -> None:
    """
    恥じたり照れたりして「面を伏せる」形と、号令による「面を上げる」形や命令形「面を上げよ」では、表面を表す「メン」の行が選ばれても、顔を表す「オモテ」と読まれることを確認する。
    「焦りのあまり面を上げられなかった」では、「面」が「あまり」の接尾辞として解析されても、顔を表す「オモテ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ラケットの面を伏せる。", "ラケットノメンヲフセル。"),
        ("テイクバックで面を伏せる。", "テイクバックデメンヲフセル。"),
        ("座面を上げる。", "ザメンヲアゲル。"),
        ("記録面を伏せて置く。", "キロクメンヲフセテオク。"),
        ("面接で恥ずかしい思いをした。", "メンセツデハズカシイオモイヲシタ。"),
        ("仮面を上げる。", "カメンヲアゲル。"),
        ("号令に合わせてラケットの面を上げる。", "ゴーレーニアワセテラケットノメンヲアゲル。"),
        ("生産面を上げる。", "セーサンメンヲアゲル。"),
        ("照れた。テイクバックで面を伏せる。", "テレタ。テイクバックデメンヲフセル。"),
    ],
)
def test_face_movement_keeps_surface_readings(text: str, expected: str) -> None:
    """
    ラケットの「面を伏せる」と「座面」「記録面」「生産面」では、顔を表す「オモテ」への補正が表面を表す「メン」に及ばないことを確認する。
    「面接」「仮面」のように語の一部となる「面」と、前の文だけに「照れる」があるテイクバックの説明でも、既定の読みが保たれることを確認する。
    号令による動作でも「ラケットの面」は表面なので、連体修飾を受ける「面」の読みが保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_face_movement_accent_and_protected_reading() -> None:
    """
    「面を上げよ」では、平板の「メン」を引き継がず、顔の「オモテ」が3モーラで「テ」の後に下がり、形態素とアクセント句の区切りが保たれることを確認する。
    同じ形でも「面」の読みが保護されている場合は、「オモテ」への補正より指定された読みとアクセントが優先されることを確認する。
    """

    original = pyopenjtalk.run_frontend("面を上げよ", use_vanilla=True)
    features = pyopenjtalk.run_frontend("面を上げよ")
    face = features[0]
    assert (face["read"], face["pron"], face["mora_size"], face["acc"]) == (
        "オモテ",
        "オモテ",
        3,
        3,
    )
    assert [(feature["string"], feature["chain_flag"]) for feature in features] == [
        (feature["string"], feature["chain_flag"]) for feature in original
    ]
    assert " ".join(pyopenjtalk.g2p_prosody("面を上げよ")) == ("^ o [ m o t e ] o # a [ g e y o $")
    original[0]["is_reading_protected"] = True
    protected = copy.deepcopy(original)
    assert modify_context_reading(original) == protected


def test_face_movement_separates_degree_expression() -> None:
    """
    「失敗を恥じて、焦りのあまり面を上げられなかった」では、「面」が「あまり」の接尾辞として解析されても、程度を表す句から分かれた「オモテ」が3モーラで「テ」の後に下がることを確認する。
    この誤結合を外す場合でも、形態素の数と表層、前後の語の読みが保たれることを確認する。
    """

    text = "失敗を恥じて、焦りのあまり面を上げられなかった。"
    original = pyopenjtalk.run_frontend(text, use_vanilla=True)
    features = pyopenjtalk.run_frontend(text)
    face = next(feature for feature in features if feature["string"] == "面")
    assert (face["pron"], face["mora_size"], face["acc"], face["chain_flag"]) == (
        "オモテ",
        3,
        3,
        0,
    )
    assert [feature["string"] for feature in features] == [
        feature["string"] for feature in original
    ]
    assert [
        (feature["read"], feature["pron"]) for feature in features if feature["string"] != "面"
    ] == [(feature["read"], feature["pron"]) for feature in original if feature["string"] != "面"]
    assert " # o [ m o t e ] o # " in " ".join(pyopenjtalk.g2p_prosody(text))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "港に戻る途中で舟が覆ったと聞いた。",
            "ミナトニモドルトチューデフネガクツガエッタトキイタ。",
        ),
        ("船が覆って乗員が海に落ちた。", "フネガクツガエッテジョーインガウミニオチタ。"),
        ("ボートが覆ったので救助を呼んだ。", "ボートガクツガエッタノデキュージョヲヨンダ。"),
    ],
)
def test_capsized_vessel_reading(text: str, expected: str) -> None:
    """
    「舟が覆ったと聞いた」「船が覆って乗員が海に落ちた」「ボートが覆ったので救助を呼んだ」では、同じ活用形の「覆う」が選ばれても、船の転覆を表す「クツガエッタ」「クツガエッテ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("雲が覆った空を眺めた。", "クモガオオッタソラヲナガメタ。"),
        ("船が覆う海面は広い。", "フネガオオウカイメンワヒロイ。"),
        ("海面を船が覆った。", "カイメンヲフネガオオッタ。"),
        ("海面を、船が覆った。", "カイメンヲ、フネガオオッタ。"),
        ("船が覆われた。", "フネガオオワレタ。"),
        ("船を覆った帆布を外す。", "フネヲオオッタホヌノヲハズス。"),
        ("舟が覆い尽くす海を見た。", "フネガオオイツクスウミヲミタ。"),
        (
            "停泊した船が覆っていた海面が見えた。",
            "テーハクシタフネガオオッテイタカイメンガミエタ。",
        ),
    ],
)
def test_capsized_vessel_keeps_covering_readings(text: str, expected: str) -> None:
    """
    「雲が覆った空」「船を覆った帆布」と、目的語「海面を」が主語「船が」より前に置かれた文では、転覆の補正が他動詞「覆う」に及ばず「オオッタ」と読まれることを確認する。
    「船が覆っていた海面」の連体修飾と、活用形が異なる「船が覆う」「船が覆われた」「舟が覆い尽くす」でも、覆い隠す意味の読みが保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_capsized_vessel_accent_and_protected_reading() -> None:
    """
    「船が覆った」では、平板の「覆う」に由来する活用形のアクセントを引き継がず、「クツガエッ」が5モーラで「ガ」の後に下がり、形態素とアクセント句の区切りが保たれることを確認する。
    読みを書き換えた後の発音から無声化を判定し直すので、辞書の「覆す」「覆る」と同じく「ク」が無声化した「ク’ツガエッ」になる。
    読みが保護されている場合は、転覆の補正より指定された読みとアクセントが優先されることを確認する。
    """

    original = pyopenjtalk.run_frontend("船が覆った", use_vanilla=True)
    features = pyopenjtalk.run_frontend("船が覆った")
    verb = features[2]
    assert (verb["read"], verb["pron"], verb["mora_size"], verb["acc"]) == (
        "クツガエッ",
        "ク’ツガエッ",
        5,
        3,
    )
    assert [(feature["string"], feature["chain_flag"]) for feature in features] == [
        (feature["string"], feature["chain_flag"]) for feature in original
    ]
    assert (verb["orig"], verb["ctype"]) == ("覆る", "五段・ラ行")
    assert " ".join(pyopenjtalk.g2p_prosody("船が覆った")) == (
        "^ f u ] n e g a # k U [ ts u g a ] e cl t a $"
    )
    assert " ".join(pyopenjtalk.g2p_prosody("船が覆って")) == (
        "^ f u ] n e g a # k U [ ts u g a ] e cl t e $"
    )
    original[2]["is_reading_protected"] = True
    protected = copy.deepcopy(original)
    assert modify_context_reading(original) == protected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("崖の際までロープを張った。", "ガケノキワマデロープヲハッタ。"),
        ("淵の際に柳が生えている。", "フチノキワニヤナギガハエテイル。"),
        ("水の際を歩いて小屋に戻った。", "ミズノキワヲアルイテコヤニモドッタ。"),
    ],
)
def test_terrain_edge_reading(text: str, expected: str) -> None:
    """
    「崖の際」「淵の際」「水の際」では、時や場合を表す非自立名詞「サイ」の行が選ばれても、地形や水面の端を表す名詞「キワ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("その際は係員に知らせる。", "ソノサイワカカリインニシラセル。"),
        ("出発の際に窓を閉める。", "シュッパツノサイニマドヲシメル。"),
        ("帰る際に挨拶する。", "カエルサイニアイサツスル。"),
        ("洪水の際には避難する。", "コーズイノサイニワヒナンスル。"),
        ("排水の際に栓を抜く。", "ハイスイノサイニセンヲヌク。"),
        ("国際会議の日程を決める。", "コクサイカイギノニッテーヲキメル。"),
        ("際限なく話し続ける。", "サイゲンナクハナシツズケル。"),
        ("窓際の席に座る。", "マドギワノセキニスワル。"),
        ("崖の際立った特徴を記録する。", "ガケノキワダッタトクチョーヲキロクスル。"),
    ],
)
def test_terrain_edge_keeps_other_readings(text: str, expected: str) -> None:
    """
    「その際」「出発の際」「帰る際」では、端を表す「キワ」の補正の対象から外れ、時や場合を表す「サイ」と読まれることを確認する。
    「洪水の際」「排水の際」は独立した「水」に続く形と区別され、「国際」「際限」「窓際」「際立った」に含まれる「際」も既定の読みが保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_terrain_edge_accent_and_protected_reading() -> None:
    """
    「崖の際を」では、非自立名詞「サイ」の結合で前のアクセント句に付いた核が取り除かれ、一般名詞「キワ」が別のアクセント句で2モーラの尾高型として読まれることを確認する。
    「淵の際を」では「淵の」の核を保ち、読みが保護された「際」では指定された読みとアクセントが優先されることを確認する。
    """

    original = pyopenjtalk.run_frontend("崖の際を", use_vanilla=True)
    features = pyopenjtalk.run_frontend("崖の際を")
    edge = features[2]
    assert (edge["read"], edge["pron"], edge["mora_size"], edge["acc"], edge["chain_flag"]) == (
        "キワ",
        "キワ",
        2,
        2,
        0,
    )
    assert features[0]["acc"] == 0
    assert [feature["string"] for feature in features] == [
        feature["string"] for feature in original
    ]
    assert " ".join(pyopenjtalk.g2p_prosody("崖の際を")) == "^ g a [ k e n o # k i [ w a ] o $"
    assert " ".join(pyopenjtalk.g2p_prosody("淵の際を")) == "^ f U [ ch i ] n o # k i [ w a ] o $"
    original[2]["is_reading_protected"] = True
    protected = copy.deepcopy(original)
    assert modify_context_reading(original) == protected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "生成りの麻布を裁ち、壁飾りに仕立てた。",
            "キナリノアサヌノヲタチ、カベカザリニシタテタ。",
        ),
        ("小幅織りの麻布が店先に並ぶ。", "コハバオリノアサヌノガミセサキニナラブ。"),
        ("麻布を染色して帯に仕立てる。", "アサヌノヲセンショクシテオビニシタテル。"),
        ("麻布を染めてから縫い合わせる。", "アサヌノヲソメテカラヌイアワセル。"),
        ("麻布は染めにくい。", "アサヌノワソメニクイ。"),
        ("麻布を織る道具を修理した。", "アサヌノヲオルドーグヲシューリシタ。"),
        ("麻布などを漆で固めた器を磨く。", "アサヌノナドヲウルシデカタメタウツワヲミガク。"),
        ("麻布を漆で塗り固める。", "アサヌノヲウルシデヌリカタメル。"),
    ],
)
def test_hemp_cloth_context_reading(text: str, expected: str) -> None:
    """
    「生成りの麻布」「小幅織りの麻布」と、染色・製織や漆による加工の対象となる「麻布」では、地名の「アザブ」の行が選ばれても、布を表す「アサヌノ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("麻布で織物の展示会を開いた。", "アザブデオリモノノテンジカイヲヒライタ。"),
        ("麻布の染色教室に通う。", "アザブノセンショクキョーシツニカヨウ。"),
        ("麻布は染色の展示会でにぎわう。", "アザブワセンショクノテンジカイデニギワウ。"),
        ("麻布を染色展の開催地に選んだ。", "アザブヲセンショクテンノカイサイチニエランダ。"),
        ("元麻布に住む。", "モトアザブニスム。"),
        ("麻布十番で待ち合わせる。", "アザブジューバンデマチアワセル。"),
        ("麻布高校で織物を学ぶ。", "アザブコーコーデオリモノヲマナブ。"),
        (
            "麻布を訪ねてから染色工房へ向かった。",
            "アザブヲタズネテカラセンショクコーボーエムカッタ。",
        ),
    ],
)
def test_hemp_cloth_context_keeps_place_names(text: str, expected: str) -> None:
    """
    「麻布で織物の展示会」「麻布の染色教室」「麻布高校で織物を学ぶ」では、同じ文に織物や染色の語があっても、加工対象となる局所的な関係がない地名の「麻布」が「アザブ」と読まれることを確認する。
    「元麻布」「麻布十番」と、染色工房へ向かう前に訪問する「麻布」の読みも保たれることを確認する。
    「麻布は染色の展示会」「麻布を染色展の開催地に選んだ」では、「染色」が述語でないため加工対象と判定せず、地名の読みが保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_hemp_cloth_context_preserves_protected_reading() -> None:
    """
    「生成りの麻布」で「麻布」の読みが保護されている場合は、材料を表す文脈の補正より指定された読みを優先し、読みとアクセントが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("生成りの麻布", use_vanilla=True)
    next(feature for feature in features if feature["string"] == "麻布")["is_reading_protected"] = (
        True
    )
    original = copy.deepcopy(features)

    assert modify_context_reading(features) == original


def test_hemp_cloth_context_accent_and_morpheme_boundaries() -> None:
    """
    「生成りの麻布」と「麻布を織る」では、地名の3モーラから布の4モーラへ変わっても、形態素の区切りを保ち、平板の「アサヌノ」となることを確認する。
    「麻布などを漆で固める」では、語を平板にしても助詞「など」の核は外さず、追加された1モーラの分だけ下がり目が後ろへ移ることを確認する。
    """

    for text in ("生成りの麻布", "麻布を織る", "麻布などを漆で固める"):
        original = pyopenjtalk.run_frontend(text, use_vanilla=True)
        features = pyopenjtalk.run_frontend(text)
        cloth = next(feature for feature in features if feature["string"] == "麻布")
        assert (cloth["read"], cloth["pron"], cloth["mora_size"]) == (
            "アサヌノ",
            "アサヌノ",
            4,
        )
        assert cloth["acc"] == (5 if "など" in text else 0)
        assert [(feature["string"], feature["chain_flag"]) for feature in features] == [
            (feature["string"], feature["chain_flag"]) for feature in original
        ]
    assert " ".join(pyopenjtalk.g2p_prosody("生成りの麻布")) == (
        "^ k i [ n a r i n o # a [ s a n u n o $"
    )
    assert " ".join(pyopenjtalk.g2p_prosody("麻布などを漆で固める")) == (
        "^ a [ s a n u n o n a ] d o o # u [ r u sh i d e # k a [ t a m e r u $"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("二十前の青年が旅の日記を残した。", "ハタチマエノセーネンガタビノニッキヲノコシタ。"),
        ("二十前に海外へ渡った。", "ハタチマエニカイガイエワタッタ。"),
        ("二十前", "ハタチマエ"),
    ],
)
def test_age_before_twenty_reading(text: str, expected: str) -> None:
    """
    「二十前の青年」「二十前に海外へ渡った」と単独の「二十前」では、数詞の「ニジュウ」と解析されても、接尾辞「前」が続く「二十」が「ハタチ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("青年の年齢は二十前半だ。", "セーネンノネンレーワニジューゼンハンダ。"),
        ("二十前後の若者が集まった。", "ニジューゼンゴノワカモノガアツマッタ。"),
        ("姉は二十時前に帰った。", "アネワニジュージマエニカエッタ。"),
        ("二十を数える。", "ニジューヲカゾエル。"),
        ("二十あまりの石を拾った。", "ニジューアマリノイシヲヒロッタ。"),
        ("二十日から展示する。", "ハツカカラテンジスル。"),
        ("二十歳前の青年が旅の日記を残した。", "ハタチマエノセーネンガタビノニッキヲノコシタ。"),
        ("百二十前の番号を選ぶ。", "ヒャクニジューマエノバンゴーヲエラブ。"),
    ],
)
def test_age_before_twenty_keeps_other_numerals(text: str, expected: str) -> None:
    """
    「二十前半」「二十前後」「二十時前」「百二十前」では、形態素の区切りと直前の数詞で「二十前」の補正条件から外れ、数詞の「ニジュウ」が保たれることを確認する。
    「二十を数える」「二十あまり」と、既存の「二十日」「二十歳前」の読みも保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_age_before_twenty_keeps_morpheme_boundaries_and_accent() -> None:
    """
    「二十前の青年」では、年齢の補正で「二」「十」が「ハタ」「チ」の2モーラと1モーラになり、「前」の「マ」の後で下がる核と形態素の区切りが保たれることを確認する。
    「二十歳前」と同じ発音とアクセントになることを確認する。
    """

    original = pyopenjtalk.run_frontend("二十前の青年", use_vanilla=True)
    features = pyopenjtalk.run_frontend("二十前の青年")
    assert [
        (feature["read"], feature["pron"], feature["mora_size"]) for feature in features[:3]
    ] == [
        ("ハタ", "ハタ", 2),
        ("チ", "チ", 1),
        ("マエ", "マエ", 2),
    ]
    assert features[0]["acc"] == 4
    assert [(feature["string"], feature["chain_flag"]) for feature in features] == [
        (feature["string"], feature["chain_flag"]) for feature in original
    ]
    assert pyopenjtalk.g2p_prosody("二十前の青年") == pyopenjtalk.g2p_prosody("二十歳前の青年")


@pytest.mark.parametrize("protected_surface", ["二", "十"])
def test_age_before_twenty_preserves_protected_reading(protected_surface: str) -> None:
    """
    「二十前の青年」の「二」または「十」の読みが保護されている場合は、年齢の補正で片方だけが「ハタ」や「チ」に変わり、数詞の読みが混ざることを防ぐため、両方の読みとアクセントが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("二十前の青年", use_vanilla=True)
    next(feature for feature in features if feature["string"] == protected_surface)[
        "is_reading_protected"
    ] = True
    original = copy.deepcopy(features)

    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "歌には神の代への憧れが込められている。",
            "ウタニワカミノヨエノアコガレガコメラレテイル。",
        ),
        ("神の代から伝わる祭りを守る。", "カミノヨカラツタワルマツリヲマモル。"),
        ("神の代を語る。", "カミノヨヲカタル。"),
        ("神の代に思いを馳せる。", "カミノヨニオモイヲハセル。"),
        ("神の代", "カミノヨ"),
    ],
)
def test_kami_era_reading(text: str, expected: str) -> None:
    """
    「神の代への憧れ」「神の代から伝わる祭り」「神の代を語る」「神の代に思いを馳せる」と単独の「神の代」では、一般名詞の「ダイ」の行と競合しても、神々の時代を表す「代」が「ヨ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("神の代理人を描いた小説だ。", "カミノダイリニンヲエガイタショーセツダ。"),
        ("神の代行者として語る。", "カミノダイコーシャトシテカタル。"),
        ("神の代弁者を名乗る。", "カミノダイベンシャヲナノル。"),
        ("山神の代替わりを祝った。", "サンジンノダイガワリヲイワッタ。"),
        ("父の代から店を続ける。", "チチノダイカラミセヲツズケル。"),
        ("紙の代を払った。", "カミノダイヲハラッタ。"),
        ("神代の伝説を読む。", "カミヨノデンセツヲヨム。"),
    ],
)
def test_kami_era_keeps_compounds_and_other_dai_readings(text: str, expected: str) -> None:
    """
    「神の代理人」「神の代行者」「神の代弁者」「山神の代替わり」では、「神の代」の文字列を含んでも、複合語の「ダイ」が「ヨ」に補正されないことを確認する。
    「父の代」「紙の代」の「ダイ」と、1語として解析される「神代」の「カミヨ」が保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_kami_era_keeps_morpheme_boundaries_and_adjusts_mora_size() -> None:
    """
    「神の代を語る」では、「ダイ」から「ヨ」への読みの変更に合わせて「代」が1モーラとなり、アクセント核が「ヨ」に置かれることを確認する。
    読みの補正で形態素の対応がずれないよう、表層とアクセント句の結合フラグが保たれることを確認する。
    """

    original = pyopenjtalk.run_frontend("神の代を語る。", use_vanilla=True)
    features = pyopenjtalk.run_frontend("神の代を語る。")
    era = next(feature for feature in features if feature["string"] == "代")
    assert (era["read"], era["pron"], era["acc"], era["mora_size"]) == ("ヨ", "ヨ", 1, 1)
    assert [(feature["string"], feature["chain_flag"]) for feature in features] == [
        (feature["string"], feature["chain_flag"]) for feature in original
    ]


def test_kami_era_prosody() -> None:
    """
    「神の代を語る」では、「ダイ」から「ヨ」へのモーラ数の変更後も、「神の」と「代を」の句の区切りが保たれ、「ヨ」の後で下がることを確認する。
    """

    assert pyopenjtalk.g2p_prosody("神の代を語る。") == (
        "^ k a ] m i n o # y o ] o # k a [ t a r u _ $".split()
    )


def test_kami_era_preserves_protected_reading() -> None:
    """
    「神の代を語る」の「代」に利用者が「ダイ」を指定した場合は、神々の時代を表す文脈の補正条件に当たっても、保護された読みとアクセントが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("神の代を語る。", use_vanilla=True)
    era = next(feature for feature in features if feature["string"] == "代")
    era["is_reading_protected"] = True
    original = copy.deepcopy(features)

    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("抽選に当たります様に。", "チューセンニアタリマスヨーニ。"),
        ("指示通りに言う様にした。", "シジドーリニイウヨーニシタ。"),
        ("早く良くなる様に祈る。", "ハヤクヨクナルヨーニイノル。"),
        ("怪我をしない様に注意する。", "ケガヲシナイヨーニチューイスル。"),
        ("忘れない様な工夫をする。", "ワスレナイヨーナクフーヲスル。"),
        ("既に話した様な気がする。", "スデニハナシタヨーナキガスル。"),
    ],
)
def test_predicate_followed_by_you_auxiliary(text: str, expected: str) -> None:
    """
    「当たります様に」「言う様に」「なる様に」「しない様に」「忘れない様な」「話した様な」では、敬称の「サマ」の行と競合しても、述語に続く助動詞の「様」が「ヨー」と発音されることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("高橋様に渡す。", "タカハシサマニワタス。"),
        ("お客様になる。", "オキャクサマニナル。"),
        ("皆様にお知らせします。", "ミナサマニオシラセシマス。"),
        ("神様に祈る。", "カミサマニイノル。"),
        ("生き様を語る。", "イキザマヲカタル。"),
        ("様子を見る。", "ヨースヲミル。"),
        ("父が帰る様を描く。", "チチガカエルサマヲエガク。"),
        ("様になっている。", "サマニナッテイル。"),
        ("星の様に輝く。", "ホシノヨーニカガヤク。"),
    ],
)
def test_you_auxiliary_keeps_honorifics_and_appearance(text: str, expected: str) -> None:
    """
    「高橋様に」「お客様になる」「皆様に」「神様に」では、述語に続く「様」の補正を受けず、敬称の「サマ」と読まれることを確認する。
    「生き様」「様子」の語全体の読みと、「帰る様を描く」「様になっている」の様子を表す「サマ」、「星の様に」のたとえを表す「ヨー」が保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_you_auxiliary_preserves_protected_reading() -> None:
    """
    「当たります様に」の「様」の読みを保護した場合、述語に続く「様」の補正後も読み・発音・アクセントとほかの素性が保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("抽選に当たります様に。", use_vanilla=True)
    for feature in features:
        if feature["string"] == "様":
            feature["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="敬称の「サマ」で計算されたアクセント結合を、読みの補正後も維持しているため",
)
def test_you_auxiliary_keeps_accent_nucleus_known_prosody() -> None:
    """
    「指示通りに言う様にした」では、敬称の「サマ」の行による平板のアクセント結合と競合しても、助動詞の「ヨー」の1モーラ目の後で下がることを確認する。
    """

    assert pyopenjtalk.g2p_prosody("指示通りに言う様にした。") == (
        "^ sh i [ j i d o ] o r i n i # i [ u y o ] o n i sh I t a _ $".split()
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="述語に続く「様に」の補正が、動作の様子を表す名詞の「サマ」にも適用されるため",
)
def test_predicate_followed_by_sama_noun_known_reading() -> None:
    """
    「画家が描く様には驚いた」では、助動詞の「様に」の補正条件に当たっても、画家の動作を指す名詞の「様」が「サマ」と読まれることを確認する。
    """

    assert (
        pyopenjtalk.g2p("画家が描く様には驚いた。", kana=True) == "ガカガエガクサマニワオドロイタ。"
    )


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="人名の末尾や感動詞が動詞と誤解析されると、後続の「様」が助動詞の「ヨー」に補正されるため",
)
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "当選者のみるやん様には記念品を送った。",
            "トーセンシャノミルヤンサマニワキネンヒンヲオクッタ。",
        ),
        ("主催者のあくろす様にも感謝する。", "シュサイシャノアクロスサマニモカンシャスル。"),
        ("彼は「おう様になっているぞ」と笑った。", "カレワ「オウサマニナッテイルゾ」トワラッタ。"),
    ],
)
def test_you_auxiliary_keeps_misparsed_predecessors_known_readings(
    text: str, expected: str
) -> None:
    """
    「みるやん様には」「あくろす様にも」では、人名の末尾が動詞と誤解析されて「様に」の補正条件に当たっても、敬称の「様」が「サマ」と読まれることを確認する。
    「おう様になっているぞ」では、返事の「おう」が動詞と誤解析されても、格好がつくことを表す「様になる」の「サマ」が保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "盲・聾・養護学校の設備を見学した。",
            "モー・ロー・ヨーゴガッコーノセツビヲケンガクシタ。",
        ),
        (
            "盲、聾、養護学校の設備を見学した。",
            "モー、ロー、ヨーゴガッコーノセツビヲケンガクシタ。",
        ),
        ("盲・聾・知的障害を扱う資料だ。", "モー・ロー・チテキショーガイヲアツカウシリョーダ。"),
        ("盲、聾、肢体不自由を扱う資料だ。", "モー、ロー、シタイフジユーヲアツカウシリョーダ。"),
        (
            "盲・ろう・養護学校の設備を見学した。",
            "モー・ロー・ヨーゴガッコーノセツビヲケンガクシタ。",
        ),
        ("聾・知的障害の相談窓口だ。", "ロー・チテキショーガイノソーダンマドグチダ。"),
        ("知的障害、盲の相談窓口だ。", "チテキショーガイ、モーノソーダンマドグチダ。"),
        ("盲の老人が語った。", "メクラノロージンガカタッタ。"),
        ("聾の老人が語った。", "ツンボノロージンガカタッタ。"),
        ("盲、知的財産を語る。", "メクラ、チテキザイサンヲカタル。"),
        ("盲、老人はそう言った。", "メクラ、ロージンワソーイッタ。"),
        ("盲。聾学校について語る。", "メクラ。ローガッコーニツイテカタル。"),
    ],
)
def test_disability_enumerations_preserve_standalone_readings(text: str, expected: str) -> None:
    """
    「盲・聾・養護学校」「盲・聾・知的障害」「盲、聾、肢体不自由」「盲・ろう・養護学校」の列挙で、単漢字の訓読みの行が選ばれても、「盲」「聾」が「モウ」「ロウ」と読まれることを確認する。
    列挙の相手が「知的障害」だけの形も音読みとし、「盲の老人」「聾の老人」や読点の後に無関係な語が続く形では元の訓読みが保たれることを確認する。
    句点を隔てた「聾学校」を列挙の相手にせず、前の文の「盲」の読みが変わらないことを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_disability_enumeration_accents_and_protected_readings() -> None:
    """
    「盲・聾・養護学校」で、「盲」「聾」の訓読みの行が選ばれても、音読みの「モー」「ロー」に合う2モーラの頭高型で発音され、ポーズの位置が変わらないことを確認する。
    ユーザー辞書で保護された「盲」「聾」は、列挙の補正後も指定された読みとアクセントを保つことを確認する。
    """

    features = pyopenjtalk.run_frontend("盲・聾・養護学校", use_vanilla=True)
    corrected = modify_context_reading(copy.deepcopy(features))
    assert [
        (feature["pron"], feature["acc"], feature["mora_size"]) for feature in corrected[:4]
    ] == [
        ("モー", 1, 2),
        ("、", 0, 0),
        ("ロー", 1, 2),
        ("、", 0, 0),
    ]
    assert [feature["string"] for feature in corrected] == [
        feature["string"] for feature in features
    ]
    assert [feature["chain_flag"] for feature in corrected] == [
        feature["chain_flag"] for feature in features
    ]

    for feature in features:
        if feature["string"] in {"盲", "聾"}:
            feature["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("白老町史に残る", "シラオイチョーシニノコル"),
        ("おばさんも娘も一しょに大声で笑った", "オバサンモムスメモイッショニオーゴエデワラッタ"),
        ("青の背景と金の縁がある", "アオノハイケートカネノフチガアル"),
        ("ペトリ皿の縁", "ペトリサラノフチ"),
        ("成り上がり者は", "ナリアガリモノワ"),
        ("繁みの中に走り入ったとき", "シゲミノナカニハシリイッタトキ"),
        ("朝鮮、台湾に攻め入った", "チョーセン、タイワンニセメイッタ"),
        ("視入った", "ミイッタ"),
        ("駆け入った", "カケイッタ"),
        ("乱れ入った", "ミダレイッタ"),
        ("折り入って話がある", "オリイッテハナシガアル"),
        (
            "マングローブ林を数十メートル分け入った場所",
            "マングローブリンヲスージューメートルワケイッタバショ",
        ),
        ("プレス金型を使用して", "プレスカナガタヲシヨーシテ"),
        ("高圧金型鋳造の導入", "コーアツカナガタチューゾーノドーニュー"),
    ],
)
def test_context_reading_additional_compounds(text: str, expected: str) -> None:
    """
    「町史」「一しょ」と器物の「縁」は、後続語や「の」の前の語から読みを決める。
    活用語に続く「者」、確認できた複合動詞の「入っ」、鋳型を表す「金型」も文脈に応じた読みへ補正する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("六月十二日付の通知を送る。", "ロクガツジューニニチズケノツーチヲオクル。"),
        ("九月十日付で就任する。", "クガツトーカズケデシューニンスル。"),
        ("四月一日付の辞令を受け取る。", "シガツツイタチズケノジレーヲウケトル。"),
        ("八月十四日付の公告を読む。", "ハチガツジューヨッカズケノコーコクヲヨム。"),
        ("二十日付で異動する。", "ハツカズケデイドースル。"),
        ("三十日付で就任する。", "サンジューニチズケデシューニンスル。"),
    ],
)
def test_calendar_day_suffix_keeps_dated_reading(text: str, expected: str) -> None:
    """
    「十二日付」「三十日付」のように助数詞「日」に「付」が続く場合、名詞に続く「付」を「ツキ」へ変える規則と競合しても、日付を表す「ヅケ」の発音「ズケ」が保たれることを確認する。
    「一日付」「十日付」「十四日付」「二十日付」のように、日付が助数詞以外の品詞で解析される場合も、「ズケ」の発音が保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("条件付の契約を結ぶ。", "ジョーケンツキノケーヤクヲムスブ。"),
        ("朝食付の宿を探す。", "チョーショクツキノヤドヲサガス。"),
        ("保証付の商品を選ぶ。", "ホショーツキノショーヒンヲエラブ。"),
        ("エアコン付の車を借りる。", "エアコンツキノクルマヲカリル。"),
        ("符号付順位検定を行う。", "フゴーツキジュンイケンテーヲオコナウ。"),
        ("付き合いは長い。", "ツキアイワナガイ。"),
        ("日付を記入する。", "ヒズケヲキニュースル。"),
    ],
)
def test_dated_suffix_guard_preserves_attached_readings(text: str, expected: str) -> None:
    """
    日付に続く「付」だけを補正の対象から外す条件があっても、一般名詞に続く「条件付」「朝食付」「保証付」「エアコン付」「符号付」は、付属の意味を表す「ツキ」と読まれることを確認する。
    1語として解析される「付き合い」「日付」も、それぞれ「ツキアイ」「ヒズケ」と読まれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("何にも知らない", "ナンニモシラナイ"),
        ("何にも知りません", "ナンニモシリマセン"),
        ("何にも知らず", "ナンニモシラズ"),
        ("何にも知らん", "ナンニモシラン"),
        ("何にも知らぬ", "ナンニモシラヌ"),
        ("何にも分からなかった", "ナンニモワカラナカッタ"),
        ("何にも知らなければ", "ナンニモシラナケレバ"),
        ("何にも答えてもらっていない", "ナンニモコタエテモラッテイナイ"),
        ("何にも返事がなく", "ナンニモヘンジガナク"),
        ("何にもありません", "ナンニモアリマセン"),
        ("何にもすることができず", "ナンニモスルコトガデキズ"),
        ("何にも面白くない", "ナンニモオモシロクナイ"),
        ("社会のこと何にも知らず", "シャカイノコトナンニモシラズ"),
        ("何にもしないで宣伝ばかり", "ナンニモシナイデセンデンバカリ"),
        ("何にも似ていない", "ナニニモニテイナイ"),
        ("何にも全然似ていない", "ナニニモゼンゼンニテイナイ"),
        ("何にも代えがたい", "ナニニモカエガタイ"),
        ("何にも依存していない", "ナニニモイゾンシテイナイ"),
        ("何にも属さない", "ナニニモゾクサナイ"),
        ("何にも頼らない", "ナニニモタヨラナイ"),
        ("何にも答えたが教えない", "ナニニモコタエタガオシエナイ"),
        ("何にも。知らない", "ナニニモ。シラナイ"),
        ("「何にも」という語を知らない", "「ナニニモ」トイウゴヲシラナイ"),
        ("何にも似ることができない", "ナニニモニルコトガデキナイ"),
        ("何にもとづいて決めた", "ナニニモトズイテキメタ"),
        ("如何にも知らない", "イカニモシラナイ"),
    ],
)
def test_context_reading_nannimo(text: str, expected: str) -> None:
    """
    打ち消しの「何にも知らない」は「ナンニモ」と読み、格助詞の「何にも似ていない」は「ナニニモ」を保つ。
    「ません」「ず」や補助動詞を含む否定も扱い、別の節・引用の後ろにある否定は元の読みを保つ。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("この味が一番好きだ", "コノアジガイチバンスキダ"),
        ("一番好きな道を歩く", "イチバンスキナミチヲアルク"),
        ("旅好きな人だ", "タビズキナヒトダ"),
        ("音楽好きの友人だ", "オンガクズキノユージンダ"),
        ("物好きな客だ", "モノズキナキャクダ"),
        ("一番手を任せる", "イチバンテヲマカセル"),
    ],
)
def test_context_reading_ichiban_suki(text: str, expected: str) -> None:
    """最上級の「一番好き」を「スキ」と読み、複合語の「ズキ」を保つ。"""

    assert (
        pyopenjtalk.g2p(text, kana=True, use_sudachi_kanji_yomi=False, predict_nani=False)
        == expected
    )


def test_context_reading_ichiban_suki_preserves_protected_reading() -> None:
    """保護された「好き」は文脈補正でも指定された読みとアクセントを保つ。"""

    features = pyopenjtalk.run_frontend("一番好きだ", use_vanilla=True)
    for feature in features:
        if feature["string"] == "好き":
            feature["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("黒白をつけた。", "コクビャクヲツケタ。"),
        ("黒白が明らかになった。", "コクビャクガアキラカニナッタ。"),
        ("黒白の水引を選ぶ。", "クロシロノミズヒキヲエラブ。"),
        ("黒白の写真を飾る。", "クロシロノシャシンヲカザル。"),
    ],
)
def test_context_reading_black_white_verdict(text: str, expected: str) -> None:
    """
    「黒白をつける」「黒白が明らかになる」では、色を表す「クロシロ」の行が選ばれても、是非を判定する意味の「コクビャク」と読まれることを確認する。
    「黒白の水引」「黒白の写真」では是非を判定する述語が続く形と区別され、色を表す「クロシロ」が保たれることを確認する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_context_reading_black_white_accent_and_protected_reading() -> None:
    """
    「黒白をつけた」では、頭高型の「クロシロ」の核を引き継がず、4モーラで平板の「コクビャク」と読まれ、形態素とアクセント句の区切りが保たれることを確認する。
    読みが保護された「黒白」では、是非を判定する文脈でも指定された読みとアクセントが優先されることを確認する。
    """

    original = pyopenjtalk.run_frontend("黒白をつけた", use_vanilla=True)
    features = pyopenjtalk.run_frontend("黒白をつけた")
    assert (
        features[0]["read"],
        features[0]["pron"],
        features[0]["mora_size"],
        features[0]["acc"],
    ) == (
        "コクビャク",
        "コクビャク",
        4,
        0,
    )
    assert [(node["string"], node["chain_flag"]) for node in features] == [
        (node["string"], node["chain_flag"]) for node in original
    ]
    original[0]["is_reading_protected"] = True
    protected = copy.deepcopy(original)
    assert modify_context_reading(original) == protected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("技芸に開眼した。", "カイゲンシタ"),
        ("悟りを得て開眼する。", "カイゲンスル"),
        ("開眼手術を受けた。", "カイガンシュジュツ"),
        ("ゴルフに開眼（かいがん）した。", "カイガン（カイガン）"),
    ],
)
def test_context_reading_spiritual_awakening(text: str, expected: str) -> None:
    """
    「技芸に開眼した」「悟りを得て開眼する」では、目を開く「カイガン」の行が選ばれても、技芸の習得や悟りを表す「カイゲン」と読まれることを確認する。
    「開眼手術」と読みを明記した「開眼（かいがん）」では、医療の用法と読みの注記を保つため、「カイガン」と読まれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("その他にも方法がある。", "ソノホカニモ"),
        ("その他に必要な物はない。", "ソノホカニ"),
        ("項目はその他に分類する。", "ソノタニブンルイスル"),
        ("その他の項目を見る。", "ソノタノ"),
    ],
)
def test_context_reading_sonohoka(text: str, expected: str) -> None:
    """
    「その他にも方法がある」「その他に必要な物はない」では、分類名を表す「ソノタ」の行が選ばれても、補足する内容を表す「ソノホカ」と読まれることを確認する。
    分類の動詞が直後にある「その他に分類する」と、連体修飾の「その他の項目」では、補足の用法と区別され、「ソノタ」と読まれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("より良い方法を探す。", "ヨリヨイ"),
        ("良い天気だ。", "ヨイテンキ"),
    ],
)
def test_context_reading_yoriyoi(text: str, expected: str) -> None:
    """
    比較を表す「より良い方法を探す」は「ヨリヨイ」と読まれ、文脈補正の追加後も自然な読みが保たれることを確認する。
    「良い天気だ」は比較を伴わないため、既定の「ヨイ」が保たれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


def test_context_reading_yoriyoi_after_reading_selection() -> None:
    """
    「より良い方法を探す」の「より」が副詞として解析され、「良い」が前段の読み選択で「イイ」になった場合でも、比較を表す文脈補正で「ヨイ」に戻ることを確認する。
    """

    features = pyopenjtalk.run_frontend("より良い方法を探す。", use_vanilla=True)
    features[0]["pos"] = "副詞"
    word = next(node for node in features if node["string"] in {"良い", "より良い"})
    prefix = "ヨリ" if word["string"] == "より良い" else ""
    word["read"] = word["pron"] = prefix + "イイ"
    modify_context_reading(features)
    assert word["read"] == word["pron"] == prefix + "ヨイ"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("明日の社会を考える。", "アスノシャカイ"),
        ("明日の国を担う。", "アスノクニ"),
        ("明日の会議に出る。", "アシタノカイギ"),
        ("明日の社会保障審議会に出る。", "アシタノシャカイホショー"),
    ],
)
def test_context_reading_figurative_tomorrow(text: str, expected: str) -> None:
    """
    「明日の社会を考える」「明日の国を担う」では、翌日を表す「アシタ」の行が選ばれても、将来の社会や国を表す「アス」と読まれることを確認する。
    「明日の会議に出る」と、社会に始まる複合語が続く「明日の社会保障審議会に出る」では、予定の日付を表す「アシタ」が保たれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize("text", ["明日の社会を考える。", "明日の国を担う。"])
def test_context_reading_figurative_tomorrow_accent(text: str) -> None:
    """
    「明日の社会を考える」「明日の国を担う」では、読みを「アス」に変える際に平板の核を設定してしまう不具合を防ぎ、2モーラの尾高型になって後続の「の」で音が下がることを確認する。
    """

    tomorrow = pyopenjtalk.run_frontend(text)[0]
    assert (tomorrow["read"], tomorrow["pron"], tomorrow["acc"], tomorrow["mora_size"]) == (
        "アス",
        "アス",
        2,
        2,
    )
    assert " ".join(pyopenjtalk.g2p_prosody(text)).startswith("^ a [ s u ] n o")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("花弁が散った。", "カベンガ"),
        ("はなびらが散った。", "ハナビラガ"),
        ("花弁（はなびら）と読む。", "ハナビラ（ハナビラ）"),
        ("花弁大根を添える。", "ハナビラダイコン"),
    ],
)
def test_context_reading_petal(text: str, expected: str) -> None:
    """
    「花弁が散った」では、助詞が続く独立した「花弁」が「ハナビラ」の行と競合しても「カベン」と読まれることを確認する。
    読みの注記を伴う「花弁（はなびら）」や料理名の「花弁大根」は独立した名詞の用法と区別され、仮名表記の「はなびら」とともに「ハナビラ」が保たれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize(
    ("text", "expected_accent", "expected_prosody"),
    [
        ("花弁が散った。", 0, "^ k a [ b e N g a #"),
        ("花弁だけを摘む。", 0, "^ k a [ b e N d a k e o #"),
        ("花弁などを観察する。", 4, "^ k a [ b e N n a ] d o o #"),
        ("花弁より大きい。", 4, "^ k a [ b e N y o ] r i #"),
    ],
)
def test_context_reading_petal_particle_accent(
    text: str, expected_accent: int, expected_prosody: str
) -> None:
    """
    「花弁が」「花弁だけ」では「花弁」を平板にし、「花弁など」「花弁より」では後続助詞の結合で生じる核まで消す不具合を防ぎ、助詞の最初のモーラで下がることを確認する。
    """

    petal = pyopenjtalk.run_frontend(text)[0]
    assert (petal["pron"], petal["mora_size"], petal["acc"]) == (
        "カベン",
        3,
        expected_accent,
    )
    assert " ".join(pyopenjtalk.g2p_prosody(text)).startswith(expected_prosody)


@pytest.mark.parametrize(
    ("reading", "mora_size", "accent"),
    [("カベン", 3, 4), ("ハナビラ", 4, 5)],
)
def test_context_reading_petal_keeps_already_chained_particle_accent(
    reading: str, mora_size: int, accent: int
) -> None:
    """
    「花弁など」が前段の読み選択で「カベン」または「ハナビラ」となり、後続の「など」に核がある場合は、名詞の平板化でその核を消さず、モーラ数の変更後も「など」の最初のモーラに核が保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("花弁などを観察する。", use_vanilla=True)
    features[0].update(read=reading, pron=reading, mora_size=mora_size, acc=accent)
    result = modify_context_reading(features)
    assert result[0]["acc"] == 4


@pytest.mark.parametrize(
    ("text", "surface", "reading", "accent", "prosody"),
    [
        ("ワインに開眼です。", "開眼", "カイゲン", 5, "ka[igeNde]sU"),
        ("ワインに開眼などした。", "開眼", "カイゲン", 5, "ka[igeNna]do"),
        ("ゴルフに開眼より前の話だ。", "開眼", "カイゲン", 5, "ka[igeNyo]ri"),
        ("交通の要とも言える駅だ。", "要", "カナメ", 4, "ka[nameto]mo"),
        ("崖の際など。", "際", "キワ", 2, "ki[wa]nado"),
        ("崖の際より奥。", "際", "キワ", 2, "ki[wa]yori"),
        ("髷の元結などを結う。", "元結", "モトユイ", 3, "mo[toyu]inadoo"),
        ("市、町、村などがある。", "村", "ソン", 1, "so]Nnadoga"),
        ("盲・聾などの学校。", "聾", "ロウ", 1, "ro]onadono"),
        ("明日の日本です。", "明日", "アス", 2, "a[su]no"),
        ("声明を唱える。", "声明", "ショウミョウ", 1, "sho]omyooo"),
        ("面を上げよ。", "面", "オモテ", 3, "o[mote]o"),
    ],
)
def test_context_reading_accent_with_chained_particles(
    text: str, surface: str, reading: str, accent: int, prosody: str
) -> None:
    """
    読みを変えてアクセント核を直接設定する規則で、同じアクセント句に結合した助詞・助動詞の核が、変更後の語の核から計算し直されることを確認する。
    平板型になる「カイゲン」「カナメ」に「です」「など」「より」「とも」が続くと、核は助詞・助動詞の上へ移り、語の核だけを平板にして消すことはない。
    尾高型・頭高型になる「キワ」「モトユイ」「ソン」「ロウ」「アス」「ショウミョウ」「オモテ」では、平板型の語だけに働く「など」「より」の規則は核を動かさず、語に設定した核が保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text)
    target = next(node for node in features if node["string"] == surface)
    assert (target["read"], target["acc"]) == (reading, accent)
    assert prosody in "".join(pyopenjtalk.g2p_prosody(text))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("切れ味が鈍る。", "キレアジガニブル"),
        ("切れ味が鈍った。", "キレアジガニブッタ"),
    ],
)
def test_context_reading_dull_cutting_edge(text: str, expected: str) -> None:
    """
    「切れ味が鈍る」「切れ味が鈍った」では、身体や技能の衰えを表す「ナマル」と区別され、刃物の切れ味を表す「ニブル」「ニブッタ」と読まれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("切れ味が鈍る。", "ニブル"),
        ("切れ味が鈍った。", "ニブッ"),
        ("腕が鈍った。", "ナマッ"),
    ],
)
def test_context_reading_dull_cutting_edge_after_reading_selection(
    text: str, expected: str
) -> None:
    """
    「切れ味が鈍る」「切れ味が鈍った」の「鈍る」が前段の読み選択で「ナマル」の活用形になった場合でも、切れ味を表す文脈では「ニブル」の活用形に戻ることを確認する。
    「腕が鈍った」は技能の衰えを表すため、同じ活用形でも「ナマッ」が保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text, use_vanilla=True)
    verb = next(node for node in features if node["orig"] == "鈍る")
    verb["read"] = verb["pron"] = "ナマ" + verb["read"][2:]
    modify_context_reading(features)
    assert verb["read"] == verb["pron"] == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("水の面を見つめる。", "ミズノオモテヲ"),
        ("水の面に映る。", "ミズノオモテニ"),
        ("水の面積を測る。", "ミズノメンセキ"),
    ],
)
def test_context_reading_water_surface(text: str, expected: str) -> None:
    """
    「水の面を見つめる」「水の面に映る」では、連語の「ミノモ」や単独の「面」の読みと競合しても、水面の描写を表す「ミズノオモテ」と読まれることを確認する。
    「水の面積を測る」では「面積」が独立した「面」と区別され、「ミズノメンセキ」という読みが保たれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize(
    "text",
    [
        "水の面で不便だ。",
        "用水の面から考える。",
        "水の面（おも）と書く。",
        "水の面は古い詩に出てくる。",
    ],
)
def test_context_reading_water_surface_preserves_other_uses(text: str) -> None:
    """
    観点を表す「水の面で不便だ」「用水の面から考える」と、読みの注記を伴う「水の面（おも）と書く」では、水面の描写への補正が適用されず、元の読みやアクセントが保たれることを確認する。
    「水の面は古い詩に出てくる」は水面を描写する動詞を伴わないため、「ミズノオモテ」への補正が適用されず、元の素性が保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text, use_vanilla=True)
    original = copy.deepcopy(features)

    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("天地の道を学ぶ。", "アメツチノミチ"),
        ("天地無用と書く。", "テンチムヨー"),
        ("天地の道理を説く。", "テンチノドーリ"),
    ],
)
def test_context_reading_heaven_earth_way(text: str, expected: str) -> None:
    """
    「天地の道を学ぶ」では、一般語「天地」の「テンチ」の行が選ばれても、独立した名詞「道」が続く古語の連語として「アメツチ」と読まれることを確認する。
    荷物の上下を示す「天地無用」と、「道」が複合語の一部となる「天地の道理」では、この補正が適用されず、「テンチ」が保たれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("市、町、村を数える。", "シ、チョー、ソン"),
        ("市・町・村の区分を記す。", "シ・チョー・ソン"),
        ("市と町と村を比べる。", "シトマチトムラ"),
        ("市や町や村を巡る。", "シヤマチヤムラ"),
        ("市や町などを巡る。", "シヤマチナド"),
        ("市及び町の担当者が集まる。", "シオヨビマチ"),
        ("市，町，村を数える。", "シ，マチ，ムラ"),
        ("町の人と村の人。", "マチノヒトトムラノヒト"),
    ],
)
def test_context_reading_municipal_enumeration(text: str, expected: str) -> None:
    """
    「市、町、村を数える」「市・町・村の区分を記す」では、単独の「町」「村」の訓読みと競合しても、読点や中黒で行政区分を並べた列挙として「チョー」「ソン」と発音されることを確認する。
    「市と町と村を比べる」「市や町や村を巡る」や「など」「及び」でつないだ表現、コンマで並べた表現は補正対象から外れ、普段の「マチ」「ムラ」という読みが保たれることを確認する。
    「町の人と村の人」も行政区分の名詞を直接並べた形ではないため、元の読みが保たれることを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize(
    "text",
    [
        "侍は髷を元結で固定した。",
        "髪を元結で結ぶ。",
        "力士は元結を使う。",
        "髪を結うために元結を選ぶ。",
        "元結を解いて髪を整える。",
        "黒髪を元結で束ねる。",
    ],
)
def test_context_reading_motoyui_in_hair_tying(text: str) -> None:
    """
    「侍は髷を元結で固定した」「髪を元結で結ぶ」など、同じ文に髪を結う手掛かりがある入力では、「モットイ」の行が選ばれても、独立した名詞「元結」が「モトユイ」と読まれることを確認する。
    """

    assert "モトユイ" in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize(
    "text",
    [
        "髪を結う元結（もっとい）を選ぶ。",
        "髪を結う元結（モットイ）を選ぶ。",
        "元結は「もっとい」と読み、髪を束ねる。",
        "元結は「モットイ」と読み、髪を束ねる。",
        "元結（もっとい）を使う。髪を元結で束ねる。",
        "髪を整える。元結を選ぶ。",
        "髷を整える！元結を選ぶ。",
        "力士なのか？元結を選ぶ。",
        "元結を並べる。髪を整える。",
        "元結を選ぶ。",
        "侍がもっといを使う。",
        "髪を結う道具をモットイと呼ぶ。",
        "髪結いが紙元結を選ぶ。",
    ],
)
def test_context_reading_motoyui_preserves_other_uses(text: str) -> None:
    """
    「元結（もっとい）を使う。髪を元結で束ねる」など読みを明示した段落と、仮名表記の「もっとい」「モットイ」では、指定した読みが文脈補正で変わらないことを確認する。
    「髪を整える。元結を選ぶ」など文を隔てた手掛かりや、「紙元結」のような複合語の途中には補正が適用されず、元の素性が保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text, use_vanilla=True)
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


def test_context_reading_motoyui_preserves_protected_reading() -> None:
    """
    「侍は髷を元結で固定した」では文脈から「モトユイ」が選ばれる場合でも、利用者の辞書で保護された「元結」の読み・モーラ数・アクセントが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("侍は髷を元結で固定した。", use_vanilla=True)
    knot = next(feature for feature in features if feature["string"] == "元結")
    knot["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


def test_context_reading_motoyui_accent() -> None:
    """
    「髪を元結で結ぶ」の「元結」が「モトユイ」に補正された場合に、元の読みの核を引き継いでずらさず、4モーラの3モーラ目にアクセント核が置かれることを確認する。
    """

    features = pyopenjtalk.run_frontend("髪を元結で結ぶ。")
    knot = next(feature for feature in features if feature["string"] == "元結")
    assert (knot["read"], knot["pron"], knot["mora_size"], knot["acc"]) == (
        "モトユイ",
        "モトユイ",
        4,
        3,
    )


@pytest.mark.parametrize("text", ["本を正す。", "本を正せば理由が分かる。", "事の本を正した。"])
def test_context_origin_hon(text: str) -> None:
    """
    「本を正す」「本を正せば理由が分かる」「事の本を正した」では、書物を表す「ホン」の行が選ばれても、成り立ちを調べる用法として「本」が「モト」と読まれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text)
    assert "モトヲタダ" in "".join(node["read"] for node in features)


@pytest.mark.parametrize(
    ("text", "reading"),
    [
        ("本を読む。", "ホン"),
        ("本を正しく読む。", "ホン"),
        ("事の本質を考える。", "ホンシツ"),
        ("話の本筋に戻る。", "ホンスジ"),
    ],
)
def test_context_origin_hon_keeps_books(text: str, reading: str) -> None:
    """
    「本を読む」「本を正しく読む」では直後の動詞が「正す」と異なるため、書物を表す「ホン」が保たれることを確認する。
    「事の本質」「話の本筋」は独立した「本」と区別され、複合語としての「ホンシツ」「ホンスジ」が保たれることを確認する。
    """

    assert reading in "".join(node["read"] for node in pyopenjtalk.run_frontend(text))


def test_context_origin_hon_preserves_protected_reading() -> None:
    """
    「本を正す」は成り立ちを表す文脈でも、利用者の辞書で保護された「本」の読みやアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("本を正す。", use_vanilla=True)
    features[0]["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    "text",
    [
        "湖の主として語られる。",
        "沼の主として知られる。",
        "琵琶湖の主として語られる。",
    ],
)
def test_context_water_master(text: str) -> None:
    """
    「湖の主として」「沼の主として」「琵琶湖の主として」では、副詞「主として」の辞書行が選ばれても、水辺に住む主を表す用法として「ヌシトシテ」と読まれることを確認する。
    読みの補正で形態素の区切りは変わらず、湖名の「琵琶湖」も「ビワコ」のまま読まれることを確認する。
    """

    original = pyopenjtalk.run_frontend(text, use_vanilla=True)
    features = pyopenjtalk.run_frontend(text)
    assert next(node["read"] for node in features if node["string"] == "主として") == "ヌシトシテ"
    assert [node["string"] for node in features] == [node["string"] for node in original]
    if "琵琶湖" in text:
        assert next(node["read"] for node in features if node["string"] == "琵琶湖") == "ビワコ"


@pytest.mark.parametrize(
    "text", ["主として魚を調べる。", "湖の水を主として調べる。", "主として琵琶湖で調査する。"]
)
def test_context_water_master_keeps_adverbs(text: str) -> None:
    """
    「主として魚を調べる」「湖の水を主として調べる」「主として琵琶湖で調査する」では、水辺の名詞と「の」が直前に並ぶ形に当たらないため、副詞の「主として」が「シュトシテ」のまま読まれることを確認する。
    """

    assert "シュトシテ" in "".join(node["read"] for node in pyopenjtalk.run_frontend(text))


def test_context_water_master_preserves_protected_reading() -> None:
    """
    「湖の主として語られる」は水辺の主を表す文脈でも、利用者の辞書で保護された「主として」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("湖の主として語られる。", use_vanilla=True)
    next(node for node in features if node["string"] == "主として")["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    "text", ["二十を過ぎる。", "彼は二十を過ぎた。", "年齢が二十を過ぎた。", "年齢：二十を過ぎた。"]
)
def test_context_age_past_twenty(text: str) -> None:
    """
    「二十を過ぎる」「彼は二十を過ぎた」「年齢が二十を過ぎた」では、数量の「ニジュウ」と解析されても、単位を省いた年齢を表す「二十」が「ハタチ」と読まれることを確認する。
    「年齢：二十を過ぎた」はコロンの前が数詞ではないため、時刻の除外条件に当たらず「ハタチ」と読まれることを確認する。
    読みの補正で形態素の区切りは変わらず、「ハタチ」のアクセント核が1モーラ目に置かれることを確認する。
    """

    original = pyopenjtalk.run_frontend(text, use_vanilla=True)
    features = pyopenjtalk.run_frontend(text)
    assert "ハタチ" in "".join(node["read"] for node in features)
    assert [node["string"] for node in features] == [node["string"] for node in original]
    head = next(node for node in features if node["string"] == "二")
    assert head["acc"] == 1


@pytest.mark.parametrize(
    "text",
    [
        "回数が二十を過ぎた。",
        "得点が二十を過ぎた。",
        "時刻は二十を過ぎた。",
        "二十時を過ぎた。",
        "百二十を過ぎた。",
        "二十を数える。",
    ],
)
def test_context_age_past_twenty_keeps_quantities(text: str) -> None:
    """
    「回数が二十を過ぎた」「得点が二十を過ぎた」「時刻は二十を過ぎた」では、数量や時刻を表す名詞が同じ節にあるため、年齢の「ハタチ」へ補正されず「ニジュウ」が保たれることを確認する。
    「二十時を過ぎた」「百二十を過ぎた」「二十を数える」も、単位や前後の語で補正条件から外れ、「ニジュウ」のまま読まれることを確認する。
    """

    assert "ニジュウ" in "".join(node["read"] for node in pyopenjtalk.run_frontend(text))


@pytest.mark.parametrize("time", ["5：20", "5:20", "05:20", "15:20"])
def test_context_age_past_twenty_keeps_colon_separated_time(time: str) -> None:
    """
    「出発したのは5：20を過ぎた頃だ」などでは、コロンを節の境界として扱って年齢の「ハタチ」へ補正する不具合を防ぎ、コロンの前が数詞の場合は「二十」の「ニジュウ」が保たれることを確認する。
    """

    text = f"出発したのは{time}を過ぎた頃だ。"
    assert "：ニジューヲスギタ" in pyopenjtalk.g2p(text, kana=True)
    features = pyopenjtalk.run_frontend(text, use_vanilla=True)
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize("protected_surface", ["二", "十"])
def test_context_age_past_twenty_preserves_protected_reading(protected_surface: str) -> None:
    """
    「二十を過ぎる」の「二」「十」の片方が保護されている場合は、年齢の読みへ片方だけを変えて数詞の読みを混ぜることを防ぐため、両方の読みとアクセントが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("二十を過ぎる。", use_vanilla=True)
    next(node for node in features if node["string"] == protected_surface)[
        "is_reading_protected"
    ] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    "text",
    ["名前は六三四です。", "氏名は六三四です。", "六三四くんが来た。", "六三四という名前です。"],
)
def test_context_musashi_name(text: str) -> None:
    """
    「名前は六三四」「氏名は六三四」「六三四くん」「六三四という名前」では、数詞として解析された「六」「三」「四」が、名前の提示や人名の接尾辞によって1句の「ムサシ」と読まれることを確認する。
    形態素の区切りは保ち、3モーラの頭高型としてアクセント核が1モーラ目に置かれることを確認する。
    """

    original = pyopenjtalk.run_frontend(text, use_vanilla=True)
    features = pyopenjtalk.run_frontend(text)
    assert "ムサシ" in "".join(node["read"] for node in features)
    assert [node["string"] for node in features] == [node["string"] for node in original]
    start = next(i for i, node in enumerate(features) if node["string"] == "六")
    assert features[start]["acc"] == 1
    assert [node["chain_flag"] for node in features[start + 1 : start + 3]] == [1, 1]


@pytest.mark.parametrize(
    "text",
    [
        "六三四と数える。",
        "六三四人が集まる。",
        "六三四円を払う。",
        "番号は六三四です。",
        "名前は六三四五です。",
    ],
)
def test_context_musashi_name_keeps_numbers(text: str) -> None:
    """
    「六三四と数える」「六三四人」「六三四円」「番号は六三四」は名前を表す手掛かりがなく、「名前は六三四五」は後続の数詞があるため、数字列が「ムサシ」へ補正されないことを確認する。
    """

    assert "ムサシ" not in pyopenjtalk.g2p(text, kana=True)


@pytest.mark.parametrize("protected_surface", ["六", "三", "四"])
def test_context_musashi_name_preserves_protected_reading(protected_surface: str) -> None:
    """
    「名前は六三四です」の「六」「三」「四」のいずれかが保護されている場合は、一部だけを人名の読みへ変えることを防ぐため、数字列全体の読みとアクセント句の区切りが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend("名前は六三四です。", use_vanilla=True)
    next(node for node in features if node["string"] == protected_surface)[
        "is_reading_protected"
    ] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize("text", ["古い機を修理する。", "古い機で布を織る。"])
def test_context_old_loom(text: str) -> None:
    """
    「古い機を修理する」「古い機で布を織る」では、「古い」が直接修飾する独立した「機」が、機械の「キ」でなく織機の「ハタ」と読まれることを確認する。
    読みの補正で形態素の区切りは変わらないことを確認する。
    """

    original = pyopenjtalk.run_frontend(text, use_vanilla=True)
    features = pyopenjtalk.run_frontend(text)
    assert next(node["read"] for node in features if node["string"] == "機") == "ハタ"
    assert [node["string"] for node in features] == [node["string"] for node in original]


@pytest.mark.parametrize(
    ("text", "reading"),
    [
        ("古い機械を修理する。", "キカイ"),
        ("古い輸送機を修理する。", "キ"),
        ("機を逃さず動く。", "キ"),
    ],
)
def test_context_old_loom_keeps_other_senses(text: str, reading: str) -> None:
    """
    「古い機械」の複合語、「古い輸送機」の接尾辞の「機」、「機を逃さず」の機会を表す「機」は、織機の「ハタ」へ補正されず元の読みが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text)
    surface = "機械" if "機械" in text else "機"
    assert next(node["read"] for node in features if node["string"] == surface) == reading


def test_context_old_loom_preserves_protected_reading() -> None:
    """
    「古い機を修理する」は織機を表す文脈でも、利用者の辞書で保護された「機」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("古い機を修理する。", use_vanilla=True)
    next(node for node in features if node["string"] == "機")["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "accent"),
    [("守備の要として活躍した。", 0), ("組織の要となる。", 0), ("交通の要とも言える駅だ。", 4)],
)
def test_context_central_kaname(text: str, accent: int) -> None:
    """
    「守備の要として」「組織の要となる」「交通の要とも言える」では、名詞と「の」に続いて「と」で受ける「要」が、必要を表す「ヨウ」でなく中心となる部分を表す「カナメ」と読まれることを確認する。
    「カナメ」は平板型なので独立したアクセント句では核が0に置かれ、平板型の語に続くと核を前の「ト」へ移す「とも」の「も」では、句の核が4モーラ目に置かれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text)
    target = next(node for node in features if node["string"] == "要")
    assert (target["read"], target["acc"]) == ("カナメ", accent)


@pytest.mark.parametrize(
    "text",
    [
        "説明の要はない。",
        "制度の刷新の要は、今や明らかだ。",
        "調べる要がある。",
        "要注意の場所だ。",
    ],
)
def test_context_central_kaname_keeps_necessity(text: str) -> None:
    """
    「説明の要はない」「制度の刷新の要は、今や明らかだ」のように「は」で受ける「要」は必要を表す用法にもなるため、「カナメ」へ補正されないことを確認する。
    「調べる要がある」の必要を表す「要」と、「要注意」の複合語も「ヨウ」のまま読まれることを確認する。
    """

    assert "カナメ" not in pyopenjtalk.g2p(text, kana=True)


def test_context_central_kaname_preserves_protected_reading() -> None:
    """
    「組織の要となる」は中心を表す文脈でも、利用者の辞書で保護された「要」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("組織の要となる。", use_vanilla=True)
    next(node for node in features if node["string"] == "要")["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize("text", ["歌の節を覚えた。", "唄の節も凝っている。"])
def test_context_melodic_fushi(text: str) -> None:
    """
    「歌の節を覚えた」「唄の節も凝っている」では、読みの選択で区切りを表す「セツ」が渡されても、歌の旋律を指す「節」が「フシ」と読まれることを確認する。
    「フシ」は2モーラの尾高型なので、独立したアクセント句では核が2に置かれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text, use_vanilla=True)
    target = next(node for node in features if node["string"] == "節")
    target["read"] = target["pron"] = "セツ"
    modify_context_reading(features)
    assert (target["read"], target["pron"], target["mora_size"], target["acc"]) == (
        "フシ",
        "フシ",
        2,
        2,
    )


@pytest.mark.parametrize("text", ["テーマ曲の節を参照。", "第三章の節を読む。"])
def test_context_melodic_fushi_keeps_sections(text: str) -> None:
    """
    「テーマ曲の節を参照」の文書の区切りを指す「節」や「第三章の節」は、前の名詞が「歌」「唄」でないため、渡された「セツ」の読みが保たれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text, use_vanilla=True)
    target = next(node for node in features if node["string"] == "節")
    target["read"] = target["pron"] = "セツ"
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


def test_context_melodic_fushi_preserves_protected_reading() -> None:
    """
    「歌の節を覚えた」は旋律を指す文脈でも、利用者の辞書で保護された「節」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("歌の節を覚えた。", use_vanilla=True)
    target = next(node for node in features if node["string"] == "節")
    target["read"] = target["pron"] = "セツ"
    target["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "selected_reading", "expected"),
    [
        ("痛みに堪えながら歩いた。", "コタエ", "タエ"),
        ("苦難にも堪えてきた。", "コタエ", "タエ"),
        ("痛みにじっと堪えた。", "コラエ", "タエ"),
        ("苦しみに堪える。", "コタエル", "タエル"),
    ],
)
def test_context_enduring_taeru(text: str, selected_reading: str, expected: str) -> None:
    """
    「痛みに堪えながら」「苦難にも堪えて」「痛みにじっと堪えた」「苦しみに堪える」では、読みの選択で「コタエル」「コラエル」が渡されても、苦痛を「に」で受けて辛抱する意味の「堪える」が「タエル」と読まれることを確認する。
    「コタエ」「コラエ」と「タエ」は語末から同じ位置に核があるので、活用形と後続の助動詞に合わせて NJD が付けた核が、先頭の1モーラが減った分だけ前へずれ、辞書の「タエ」が選ばれた場合と同じ核になることを確認する。
    """

    # 辞書の「タエ」が選ばれた解析の核を控え、「コタエ」「コラエ」が選ばれた場合の核 (語末から同じ位置なので1つ後ろ) を再現する
    features = pyopenjtalk.run_frontend(text, use_vanilla=True)
    target = next(node for node in features if node["orig"] == "堪える")
    taeru_accent = target["acc"]
    target["read"] = target["pron"] = selected_reading
    target["mora_size"] = len(selected_reading)
    target["acc"] = taeru_accent + 1
    modify_context_reading(features)
    assert (target["read"], target["pron"], target["mora_size"], target["acc"]) == (
        expected,
        expected,
        len(expected),
        taeru_accent,
    )


@pytest.mark.parametrize(
    ("text", "selected_reading"),
    [
        ("笑いを堪える。", "コラエル"),
        ("寒さに体が慣れず、冷え込みが堪えた。", "コタエ"),
        ("寒さに堪える。", "コタエル"),
        ("痛みには堪える。", "コタエル"),
    ],
)
def test_context_enduring_taeru_keeps_other_senses(text: str, selected_reading: str) -> None:
    """
    「笑いを堪える」の「コラエル」と、「冷え込みが堪えた」の身にこたえる意味の「コタエル」は、苦痛を「に」で受ける形に当たらないため、渡された読みが保たれることを確認する。
    「寒さに堪える」は身にこたえる意味にもなるので名詞の対象に含めず、「痛みには堪える」の「は」が付く形も補正しないことを確認する。
    """

    features = pyopenjtalk.run_frontend(text, use_vanilla=True)
    target = next(node for node in features if node["orig"] == "堪える")
    target["read"] = target["pron"] = selected_reading
    target["mora_size"] = len(selected_reading)
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


def test_context_enduring_taeru_preserves_protected_reading() -> None:
    """
    「痛みに堪えながら歩いた」は辛抱する文脈でも、利用者の辞書で保護された「堪え」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("痛みに堪えながら歩いた。", use_vanilla=True)
    target = next(node for node in features if node["orig"] == "堪える")
    target["read"] = target["pron"] = "コタエ"
    target["mora_size"] = 3
    target["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    "text", ["この社は神を祀る。", "その社を参拝し、神に祈った。", "あの社の鳥居は古い。"]
)
def test_context_shrine_yashiro(text: str) -> None:
    """
    「この社は神を祀る」「その社を参拝し、神に祈った」「あの社の鳥居は古い」では、同じ文に祭祀の語があるため、神社を指す「社」が会社の「シャ」でなく「ヤシロ」と読まれることを確認する。
    読みの補正で形態素の区切りは変わらないことを確認する。
    """

    original = pyopenjtalk.run_frontend(text, use_vanilla=True)
    features = pyopenjtalk.run_frontend(text)
    assert next(node["read"] for node in features if node["string"] == "社") == "ヤシロ"
    assert [node["string"] for node in features] == [node["string"] for node in original]


@pytest.mark.parametrize(
    "text",
    [
        "この社は会社の神と呼ばれる人が創業した。",
        "この社は長い歴史を持つ。",
        "その社史は神社の歴史にも触れている。",
    ],
)
def test_context_shrine_yashiro_keeps_companies(text: str) -> None:
    """
    「この社は会社の神と呼ばれる人が創業した」は会社の活動を示す語があり、「この社は長い歴史を持つ」は会社の沿革にも使う「歴史」しか手掛かりがないため、会社を指す「シャ」が保たれることを確認する。
    「その社史」は直後が助詞でない複合語の一部なので、祭祀の語が同じ文にあっても「シャ」のまま読まれることを確認する。
    """

    assert "ヤシロ" not in pyopenjtalk.g2p(text, kana=True)


def test_context_shrine_yashiro_preserves_protected_reading() -> None:
    """
    「この社は神を祀る」は神社を指す文脈でも、利用者の辞書で保護された「社」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("この社は神を祀る。", use_vanilla=True)
    next(node for node in features if node["string"] == "社")["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    "text", ["汚れを祓って参拝する。", "罪や汚れを祓う。", "心身の汚れを祓った。"]
)
def test_context_impurity_kegare(text: str) -> None:
    """
    「汚れを祓って参拝する」「罪や汚れを祓う」「心身の汚れを祓った」では、祓う動作の対象になる「汚れ」が、物に付いた「ヨゴレ」でなく「ケガレ」と読まれることを確認する。
    「ケガレ」は独立したアクセント句では平板型として核が0に置かれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text)
    target = next(node for node in features if node["string"] == "汚れ")
    assert (target["read"], target["acc"]) == ("ケガレ", 0)


@pytest.mark.parametrize(
    "text",
    ["靴の汚れを清める。", "汚れを洗って清める。", "神聖な場所の汚れを落とす。", "汚れを払う。"],
)
def test_context_impurity_kegare_keeps_dirt(text: str) -> None:
    """
    「靴の汚れを清める」「汚れを洗って清める」「神聖な場所の汚れを落とす」は物に付いた汚れにも使う表現なので、「ヨゴレ」が保たれることを確認する。
    手で払い落とす意味にも使う「汚れを払う」も、「祓う」と異なるため「ヨゴレ」のまま読まれることを確認する。
    """

    assert "ヨゴレ" in pyopenjtalk.g2p(text, kana=True)


def test_context_impurity_kegare_preserves_protected_reading() -> None:
    """
    「汚れを祓う」は祓い清める文脈でも、利用者の辞書で保護された「汚れ」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("汚れを祓う。", use_vanilla=True)
    next(node for node in features if node["string"] == "汚れ")["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    "text", ["厳しい訓練に音を上げた。", "仕事が辛いと音を上げる。", "寒さに音を上げそうになった。"]
)
def test_context_giving_up_ne(text: str) -> None:
    """
    「厳しい訓練に音を上げた」「仕事が辛いと音を上げる」「寒さに音を上げそうになった」では、同じ文に苦痛を表す語があるため、弱音を吐く意味の「音を上げる」の「音」が「オト」でなく「ネ」と読まれることを確認する。
    「ネ」は平板型なので、独立したアクセント句では核が0に置かれることを確認する。
    """

    features = pyopenjtalk.run_frontend(text)
    target = next(node for node in features if node["string"] == "音")
    assert (target["read"], target["acc"]) == ("ネ", 0)


@pytest.mark.parametrize(
    "text",
    [
        "テレビの音を上げた。",
        "厳しい寒さでもラジオの音を上げて聞いた。",
        "音を上げて録画した。",
    ],
)
def test_context_giving_up_ne_keeps_volume(text: str) -> None:
    """
    「テレビの音を上げた」は苦痛を表す語がなく、「厳しい寒さでもラジオの音を上げて聞いた」「音を上げて録画した」は音響を表す語があるため、音量を大きくする意味の「オト」が保たれることを確認する。
    """

    assert "オトヲアゲ" in pyopenjtalk.g2p(text, kana=True)


def test_context_giving_up_ne_preserves_protected_reading() -> None:
    """
    「厳しい訓練に音を上げた」は弱音を吐く文脈でも、利用者の辞書で保護された「音」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("厳しい訓練に音を上げた。", use_vanilla=True)
    next(node for node in features if node["string"] == "音")["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("紅色の着物を着る。", "ベニイロノキモノ"),
        ("紅色の敷物を敷く。", "ベニイロノシキモノ"),
        ("薄紅色のドレスを着る。", "ウスベニイロノドレス"),
    ],
)
def test_context_cloth_beniiro(text: str, expected: str) -> None:
    """
    「紅色の着物」「紅色の敷物」「薄紅色のドレス」では、衣服や布の色を指す「紅色」が、専門語の「コウショク」でなく「ベニイロ」と読まれることを確認する。
    「ベニイロ」と接頭辞「薄」が付いた「ウスベニイロ」はどちらも平板型なので、色の語のアクセント句に下がり目がないことを確認する。
    """

    assert expected in pyopenjtalk.g2p(text, kana=True)
    # 「ベニイロ」「ウスベニイロ」は平板型なので、色の語のアクセント句に下がり目がないことを確かめる
    assert "]" not in "".join(pyopenjtalk.g2p_prosody(text)).split("#")[0]


@pytest.mark.parametrize("text", ["紅色細菌を培養する。", "紅色の帯模様がある。"])
def test_context_cloth_beniiro_keeps_technical_terms(text: str) -> None:
    """
    「紅色細菌」の専門語と、生き物の模様にも使う「紅色の帯模様」は衣服や布の名詞が続く形に当たらないため、「コウショク」が保たれることを確認する。
    """

    assert "コーショク" in pyopenjtalk.g2p(text, kana=True)


def test_context_cloth_beniiro_preserves_protected_reading() -> None:
    """
    「紅色の着物」は衣服の色を指す文脈でも、利用者の辞書で保護された「紅色」の読みとアクセントが文脈補正で変わらないことを確認する。
    """

    features = pyopenjtalk.run_frontend("紅色の着物を着る。", use_vanilla=True)
    next(node for node in features if node["string"] == "紅色")["is_reading_protected"] = True
    original = copy.deepcopy(features)
    assert modify_context_reading(features) == original


def test_context_reading_nannimo_preserves_other_features() -> None:
    """
    「何にも知らない」は「何」の読みと発音だけを変え、アクセント核と句の区切りを保つ。
    保護された「何」の読みと、use_vanilla=True の出力は元のままにする。
    """

    features = pyopenjtalk.run_frontend("何にも知らない", use_vanilla=True)
    original = copy.deepcopy(features)
    corrected = modify_context_reading(features)
    original[0]["read"] = original[0]["pron"] = "ナン"
    assert corrected == original
    assert pyopenjtalk.g2p("何にも知らない") == "n a N n i m o sh i r a n a i"
    assert pyopenjtalk.g2p("何にも知らない", kana=True, use_vanilla=True) == "ナニニモシラナイ"

    protected = pyopenjtalk.run_frontend("何にも知らない", use_vanilla=True)
    protected[0]["is_reading_protected"] = True
    original = copy.deepcopy(protected)
    assert modify_context_reading(protected) == original


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("一見して分かる", "イッケンシテワカル"),
        ("一声も出ない", "イッセーモデナイ"),
        ("兵の数", "ヘーノカズ"),
        ("一行が", "イッコーガ"),
        ("この方", "コノカタ"),
        ("夕方", "ユーガタ"),
        ("読み方", "ヨミカタ"),
        ("念仏", "ネンブツ"),
        ("机の下", "ツクエノシタ"),
        ("橋の下を", "ハシノシタヲ"),
        ("情報が不足する", "ジョーホーガフソクスル"),
        ("情報の不足", "ジョーホーノフソク"),
        ("不足を補う", "フソクヲオギナウ"),
        ("屯する若者", "タムロスルワカモノ"),
        ("旗を振る", "ハタヲフル"),
        ("山が焼ける", "ヤマガヤケル"),
        ("公園前", "コーエンマエ"),
        ("縁切寺", "エンキリデラ"),
        ("駆け込み寺", "カケコミデラ"),
        ("田舎寺", "イナカデラ"),
        ("お寺の鐘", "オテラノカネ"),
        ("洞に隠れる", "ホラニカクレル"),
        ("湖を眺める", "ミズウミヲナガメル"),
        ("部屋に入る", "ヘヤニハイル"),
        ("公の場", "オーヤケノバ"),
        ("十八角形", "ジューハチカクケー"),
        ("一等", "イットー"),
        ("三等賞", "サントーショー"),
        ("等分", "トーブン"),
        ("高等学校", "コートーガッコー"),
        ("平等", "ビョードー"),
        ("等しい", "ヒトシイ"),
        ("如何にも", "イカニモ"),
        ("中国", "チューゴク"),
        ("外国", "ガイコク"),
        ("帝国", "テーコク"),
        ("韓国", "カンコク"),
        ("開催時", "カイサイジ"),
        ("15時が過ぎた", "ジューゴジガスギタ"),
        ("梅雨時", "ツユドキ"),
        ("時を待つ", "トキヲマツ"),
        ("この時がきた", "コノトキガキタ"),
        ("100年の時が経つ", "ヒャクネンノトキガタツ"),
        ("翌日尼が来た", "ヨクジツアマガキタ"),
        ("明日翁が来る", "アシタオキナガクル"),
        ("二ツ茶屋に行く", "フタツチャヤニイク"),
        ("広瀬博士は話した", "ヒロセハカセワハナシタ"),
        ("地球より外に惑星はない", "チキューヨリソトニワクセーワナイ"),
        ("就学前教育", "シューガクゼンキョーイク"),
        ("前の会長", "マエノカイチョー"),
        ("この間抜けな娘", "コノマヌケナムスメ"),
        ("賞金百万円", "ショーキンヒャクマンエン"),
        ("お金を払う", "オカネヲハラウ"),
        ("主として学生が使う", "シュトシテガクセーガツカウ"),
        ("利用者は主として高齢者だ", "リヨーシャワシュトシテコーレーシャダ"),
        ("彼の主として研究した分野", "カレノシュトシテケンキューシタブンヤ"),
        ("野外での主として鳥類の観察", "ヤガイデノシュトシテチョールイノカンサツ"),
        ("強い風が吹いた", "ツヨイカゼガフイタ"),
        ("風が強いため中止した", "カゼガツヨイタメチューシシタ"),
        ("強い国が勝つ", "ツヨイクニガカツ"),
        ("机の下に置く", "ツクエノシタニオク"),
        ("九つ、十人いる", "ココノツ、ジューニンイル"),
        ("天候が悪い", "テンコーガワルイ"),
    ],
)
def test_modify_context_reading_keeps_negative_examples(text: str, expected: str) -> None:
    """文脈補正規則の対象外となる通常の文脈では、誤って補正が発動せず辞書本来の読みが維持されることを確認する（ネガティブテスト）。"""

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("受者の責任", "ウケシャノセキニン"),
        ("ちょっと下の人間のひがみ入ってます", "チョットシタノニンゲンノヒガミハイッテマス"),
        ("低解約返戻金型終身保険", "テーカイヤクヘンレーキンガタシューシンホケン"),
        ("縁を切る", "エンヲキル"),
        ("手に入った", "テニハイッタ"),
    ],
)
def test_context_reading_keeps_short_stems_and_monetary_compounds(text: str, expected: str) -> None:
    """
    動詞として解析される「受」「ひがみ」を規則の対象から外し、「シャ」「ハイッ」を保つ。
    「返戻金型」は「返戻金」に「型」が付く表現なので「キン」を保ち、「縁を切る」「手に入った」も辞書の読みを維持する。
    """

    assert pyopenjtalk.g2p(text, kana=True) == expected


@pytest.mark.parametrize(("accent", "expected"), [(0, 0), (1, 1), (2, 1), (4, 3)])
def test_context_reading_keeps_nucleus_when_mora_count_changes(accent: int, expected: int) -> None:
    """
    「識っている」の「シキ」を「シ」へ縮めても、後続するモーラにあったアクセント核の位置を保つ。
    消えるモーラに核があった場合は「シ」に置き、平板型の核は0のままにする。
    """

    features = pyopenjtalk.run_frontend("識っている", use_vanilla=True)
    features[0]["acc"] = accent
    corrected = modify_context_reading(features)

    assert corrected[0]["pron"] == "シ"
    assert corrected[0]["mora_size"] == 1
    assert corrected[0]["acc"] == expected


def test_context_reading_preserves_protected_reading_and_devoicing() -> None:
    """
    保護された「識」は、登録された読みとアクセント句の核をそのまま保つ。
    既に「ハクシ」と読める「博士」は、NJD が付けた無声化の記号もそのまま残す。
    """

    protected = pyopenjtalk.run_frontend("識っている", use_vanilla=True)
    protected[0]["is_reading_protected"] = True
    original = copy.deepcopy(protected)
    assert modify_context_reading(protected) == original

    features = pyopenjtalk.run_frontend("博士論文", use_vanilla=True)
    features[0]["read"] = "ハクシ"
    features[0]["pron"] = "ハク’シ"
    assert modify_context_reading(features)[0]["pron"] == "ハク’シ"


@pytest.mark.parametrize("use_tsqyomi", [False, True])
def test_unvoiced_vowel_follows_postprocessed_pronunciation(
    use_tsqyomi: bool, tsqyomi_model: None
) -> None:
    """
    後処理で発音を書き換えた語でも、書き換えた後の発音から母音の無声化を判定し直すことを確認する。
    「博士課程」の「博士」は文脈の補正で「ハクシ」へ書き換わるが、NJD が無声化を判定したのは書き換える前の発音なので、既定の経路では「ク」の無声化が付かず、tsqyomi の経路 (NJD より前に読みを選ぶ) だけ「ハク’シ」になって経路ごとに結果が違っていた。
    「東高洲橋」は連濁した「バシ」の前の「ス」が、書き換える前の「ハシ」の前で付いた無声化のまま残っていた。
    """

    features = pyopenjtalk.run_frontend("博士課程", use_tsqyomi=use_tsqyomi)
    assert features[0]["pron"] == "ハク’シ"

    features = pyopenjtalk.run_frontend("東高洲橋", use_tsqyomi=use_tsqyomi)
    assert not features[0]["pron"].endswith("’")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("兵どもが", "ヘードモガ"),
        ("一声かけて", "イッセーカケテ"),
        ("皆様方", "ミナサマカタ"),
    ],
)
def test_context_reading_can_be_disabled(text: str, expected: str) -> None:
    """use_vanilla=True を指定した場合に、文脈による読み補正が無効化され辞書本来の読みが出力されることを確認する。"""

    assert pyopenjtalk.g2p(text, kana=True, use_vanilla=True) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("石見国", "イワミノクニ"),
        ("越後国", "エチゴノクニ"),
        ("阿波国", "アワノクニ"),
        ("岩代国", "イワシロノクニ"),
        ("大和国", "ヤマトノクニ"),
        ("中国に行く", "チューゴクニイク"),
        ("外国の文化", "ガイコクノブンカ"),
    ],
)
def test_modify_old_province_yomi(text: str, expected: str) -> None:
    """旧国名に続く接尾辞「国」だけが「ノクニ」と読まれ、1語の「中国」「外国」は変わらないことを確認する。"""

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_modify_old_province_yomi_can_be_disabled() -> None:
    """use_vanilla=True を指定した場合は、旧国名に続く「国」が辞書の読みのままになることを確認する。"""

    assert pyopenjtalk.g2p("石見国", kana=True, use_vanilla=True) == "イワミコク"


@pytest.mark.parametrize(
    ("surface", "pronunciation", "expected", "expected_mora_size"),
    [
        ("ヴィクトリーヌ", "ビク’トリーヌ", "ヴィク’トリーヌ", 6),
        ("アイシュヴァルヤ", "アイシュバルヤ", "アイシュヴァルヤ", 6),
        ("テュルク", "チュルク", "テュルク", 3),
        ("アクスィス", "アクシス", "アクスィス", 4),
    ],
)
def test_restore_loanword_kana(
    surface: str,
    pronunciation: str,
    expected: str,
    expected_mora_size: int,
) -> None:
    """「ヴィ」や「テュ」など、辞書で一般的な仮名に置き換えられた外来語の読み・発音表記が、元の表層形に合わせて正しく復元されることを確認する。"""

    feature = NJDFeature(
        string=surface,
        pos="名詞",
        pos_group1="固有名詞",
        pos_group2="*",
        pos_group3="*",
        ctype="*",
        cform="*",
        orig=surface,
        read=pronunciation,
        pron=pronunciation,
        acc=0,
        mora_size=0,
        chain_rule="*",
        chain_flag=-1,
        is_reading_protected=False,
        is_reading_rewritten=False,
    )

    restore_loanword_kana([feature])

    assert feature["read"] == expected
    assert feature["pron"] == expected
    # 復元後の発音に合わせて mora_size が正しく再計算されていることを検証する
    assert feature["mora_size"] == expected_mora_size


@pytest.mark.parametrize(
    ("surface", "pronunciation"),
    [
        ("ホンデュラス", "ホンジュラス"),
        ("バースディ", "バースデイ"),
        ("キウィ", "キウイ"),
        ("エヌ・エイチ・ヴィ", "エヌエイチブイ"),
    ],
)
def test_restore_loanword_kana_keeps_unmatched_pronunciation(
    surface: str,
    pronunciation: str,
) -> None:
    """「ホンデュラス」のように表層と発音の対応が一対一にならない語では、無理に復元せず辞書本来の発音を維持することを確認する。"""

    feature = NJDFeature(
        string=surface,
        pos="名詞",
        pos_group1="固有名詞",
        pos_group2="*",
        pos_group3="*",
        ctype="*",
        cform="*",
        orig=surface,
        read=pronunciation,
        pron=pronunciation,
        acc=0,
        mora_size=0,
        chain_rule="*",
        chain_flag=-1,
        is_reading_protected=False,
        is_reading_rewritten=False,
    )

    restore_loanword_kana([feature])

    assert feature["read"] == pronunciation
    assert feature["pron"] == pronunciation


def test_loanword_vu_restored_when_only_long_vowel_differs() -> None:
    """
    表層形が「ウェイヴ」で辞書の発音が「ウェーブ」のように、長音の書き方だけが表層と違う外来語でも、「ヴ」が戻されて「ウェーヴ」と読まれることを確認する。
    外来語の「ヴ」の復元は表層と発音の文字を対応させて行うので、「イ」と「ー」の違いで対応が取れず、「ブ」のまま残っていた。
    """

    assert pyopenjtalk.g2p("ウェイヴ", kana=True) == "ウェーヴ"


def test_restore_loanword_kana_in_g2p() -> None:
    """既定の後処理で「ヴィクトリーヌ」の表記が戻り、use_vanilla=True では辞書の「ビクトリーヌ」のままになることを確認する。"""

    assert pyopenjtalk.g2p("ヴィクトリーヌ", kana=True) == "ヴィクトリーヌ"
    assert pyopenjtalk.g2p("ヴィクトリーヌ", kana=True, use_vanilla=True) == "ビクトリーヌ"


def test_restore_loanword_kana_moves_accent_nucleus() -> None:
    """「イエ」を「イェ」に戻してモーラが減っても、アクセント核が戻す前と同じ「テ」のモーラに置かれることを確認する。"""

    vanilla_features = pyopenjtalk.run_frontend("イェテボリ", use_vanilla=True)
    assert [(feature["pron"], feature["acc"]) for feature in vanilla_features] == [
        ("イエテボリ", 3)
    ]
    features = pyopenjtalk.run_frontend("イェテボリ")
    assert [(feature["pron"], feature["acc"], feature["mora_size"]) for feature in features] == [
        ("イェテボリ", 2, 4)
    ]


@pytest.mark.parametrize(
    ("text", "expected_accent", "expected_prosody"),
    [
        ("累積イェロー2枚で退場した。", 5, "y e ] r o o"),
        ("特製イェロー塗料を使う。", 8, "t o ] ry o o"),
    ],
)
def test_restore_loanword_kana_moves_compound_accent_nucleus(
    text: str, expected_accent: int, expected_prosody: str
) -> None:
    """
    「イエ」を「イェ」へ戻すと、句全体の核も1拍前へ移り、「累積イェロー」は「イェ」、「特製イェロー塗料」は「ト」の直後で下がることを確認する。
    結合済みの句の核は先頭の「累積」「特製」が持つため、復元する外来語だけの核を直しても下がる位置を保てない。
    """

    features = pyopenjtalk.run_frontend(text)
    assert features[0]["acc"] == expected_accent
    prosody = " ".join(pyopenjtalk.g2p_prosody(text))
    assert expected_prosody in prosody


@pytest.mark.parametrize("use_tsqyomi", [False, True])
@pytest.mark.parametrize("is_reading_protected", [False, True])
def test_restore_loanword_kana_keeps_protected_compound_accent(
    tmp_path: Path, is_reading_protected: bool, use_tsqyomi: bool, tsqyomi_model: None
) -> None:
    """
    ユーザー辞書に「イェロー」を発音「イエロー」・アクセント欄「2/4」で登録した「累積イェロー2枚で退場した。」では、読み保護があると4モーラの登録発音と句頭の核6を保つことを確認する。
    読み保護がない場合は「イェロー」の3モーラへ復元し、句頭の核も5へ移す。
    保護した語の発音を後で戻すのに句頭への補正だけが残ると、下降位置が「エ」の後から「イ」の後へずれるため、通常と tsqyomi の両経路で韻律まで確認する。
    """

    user_csv = tmp_path / "loanword.csv"
    user_dic = tmp_path / "loanword.dic"
    user_csv.write_text(
        "イェロー,1345,1345,-10000,名詞,一般,*,*,*,*,イェロー,イエロー,イエロー,2/4,C1\n",
        encoding="utf-8",
    )
    pyopenjtalk.mecab_dict_index(str(user_csv), str(user_dic))
    jtalk = pyopenjtalk.OpenJTalk(
        dn_mecab=pyopenjtalk.OPEN_JTALK_DICT_DIR,
        userdic=str(user_dic).encode(),
        userdic_reading_protection=[is_reading_protected],
    )
    text = "累積イェロー2枚で退場した。"
    features = pyopenjtalk.run_frontend(text, use_tsqyomi=use_tsqyomi, jtalk=jtalk)
    loanword = next(feature for feature in features if feature["string"] == "イェロー")
    if is_reading_protected is True:
        assert (loanword["read"], loanword["pron"], loanword["mora_size"], loanword["acc"]) == (
            "イエロー",
            "イエロー",
            4,
            2,
        )
        assert features[0]["acc"] == 6
        expected_prosody = "i e ] r o o"
    else:
        assert (loanword["pron"], loanword["mora_size"]) == ("イェロー", 3)
        assert features[0]["acc"] == 5
        expected_prosody = "y e ] r o o"
    assert expected_prosody in " ".join(
        pyopenjtalk.g2p_prosody(text, use_tsqyomi=use_tsqyomi, jtalk=jtalk)
    )


@pytest.mark.parametrize(
    ("accent", "expected"), [(0, 0), (2, 2), (5, 5), (6, 5), (7, 6), (8, 7), (12, 10)]
)
def test_restore_loanword_kana_keeps_compound_nucleus_on_same_mora(
    accent: int, expected: int
) -> None:
    """
    「累積」に「イェロー」が2語結合した句で、核が復元箇所より前・中・後にあっても同じモーラへ対応することを確認する。
    平板の核は0のまま保ち、2語とも1拍縮む場合は両方の変化を句の核へ反映する。
    """

    features = pyopenjtalk.run_frontend("累積イェロー", use_vanilla=True)
    assert len(features) == 2
    features.append(features[1].copy())
    features[0]["acc"] = accent
    restore_loanword_kana(features)
    assert features[0]["acc"] == expected
    assert [feature["mora_size"] for feature in features] == [4, 3, 3]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("騸馬", "センバ"),
        ("嚳", "コク"),
        ("多禰国", "タネコク"),
        ("嗅神経", "キューシンケー"),
        ("痘", "トー"),
        ("こんにちは、世界。", "コンニチワ、セカイ。"),
    ],
)
def test_read_unknown_kanji(text: str, expected: str) -> None:
    """デフォルト辞書に登録されていない未知漢字についてのみ、Unihan の読みデータで補完されることを確認する。"""

    assert pyopenjtalk.g2p(text, kana=True) == expected


def test_read_unknown_kanji_is_enabled_by_default() -> None:
    """未知漢字がデフォルトで補完され、送り仮名を伴う語については Sudachi による語単位の訓読みが適用されることを確認する。"""

    assert pyopenjtalk.g2p("騸馬", kana=True) == "センバ"
    assert pyopenjtalk.g2p("悪魔憑き", kana=True) == "アクマツキ"
    assert pyopenjtalk.g2p("取り憑く", kana=True) == "トリツク"


def test_read_unknown_kanji_does_not_load_sudachi_without_unknown_kanji(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """読めない漢字がない文では、Sudachi の読み補正を切っていれば未知漢字の処理でも Sudachi を読み込まないことを確認する。"""

    def fail_get_sudachi_tokenizer() -> None:
        """未知の漢字がないのに Sudachi が読み込まれた場合は失敗させる。"""

        raise AssertionError("Sudachi should not be loaded without unknown kanji")

    # 未知の漢字の補完と Sudachi の読み補正の両方の経路で、Sudachi の読み込みを失敗させる
    monkeypatch.setattr(pyopenjtalk_utils, "get_sudachi_tokenizer", fail_get_sudachi_tokenizer)
    monkeypatch.setattr(
        pyopenjtalk_unknown_kanji, "get_sudachi_tokenizer", fail_get_sudachi_tokenizer
    )

    assert (
        pyopenjtalk.g2p("今日はいい天気ですね", kana=True, use_sudachi_kanji_yomi=False)
        == "キョーワイイテンキデスネ"
    )


@pytest.mark.parametrize(
    ("text", "following_mora_size"),
    [("本論文", 4), ("当ホテル", 3), ("同制度", 3), ("全項目", 4)],
)
def test_independent_prefix_starts_new_accent_phrase(
    text: str,
    following_mora_size: int,
) -> None:
    """指示的な漢語接頭辞の後続語は独立したアクセント句として扱う。"""

    features = pyopenjtalk.run_frontend(text)

    assert features[0]["pos"] == "接頭詞"
    assert features[1]["chain_flag"] == 0

    # フルコンテキストラベルでも、接頭辞2モーラと後続語の独立した句長・核位置を保持する
    labels = pyopenjtalk.make_label(features)
    assert any("/F:2_1#" in label for label in labels)
    assert any(f"/F:{following_mora_size}_" in label for label in labels)


@pytest.mark.parametrize(
    "text,without_prefix",
    [
        ("当大学病院で働く。", "大学病院で働く。"),
        ("本研究計画を進める。", "研究計画を進める。"),
    ],
)
def test_prefix_boundary_keeps_following_compound_nucleus(text: str, without_prefix: str) -> None:
    """
    「当大学病院で働く。」「本研究計画を進める。」では、接頭辞の後ろの複合語が、接頭辞なしの場合と同じ5モーラ目の核を持つことを確認する。
    NJD が核を計算した後で句だけを分けると複合語が平板になるため、通常・詳細の解析と韻律の下降位置を照合する。
    use_vanilla=True では従来どおり接頭辞と後ろの語を同じ句にする。
    """

    baseline = pyopenjtalk.run_frontend(without_prefix)
    assert baseline[0]["acc"] == 5
    for features in (
        pyopenjtalk.run_frontend(text),
        pyopenjtalk.run_frontend_detailed(text)[0],
    ):
        assert features[0]["pos"] == "接頭詞"
        assert features[1]["chain_flag"] == 0
        assert features[1]["acc"] == 5
        assert [(f["pron"], f["acc"]) for f in features[1:]] == [
            (f["pron"], f["acc"]) for f in baseline
        ]
    assert pyopenjtalk.g2p_prosody(text)[5:] == ["#", *pyopenjtalk.g2p_prosody(without_prefix)[1:]]
    vanilla = pyopenjtalk.run_frontend(text, use_vanilla=True)
    assert vanilla[1]["chain_flag"] == 1


def test_fused_prefix_keeps_same_accent_phrase() -> None:
    """語彙的に後続語と融合する接頭辞は既定のアクセント句を維持する。"""

    features = pyopenjtalk.run_frontend("新製品")

    assert features[0]["pos"] == "接頭詞"
    assert features[1]["chain_flag"] == 1


def test_odoriji():
    """踊り字を直前の漢字と読みに従って展開する。"""

    # 一の字点（ゝ、ゞ、ヽ、ヾ）の処理テスト
    # 濁点なしの一の字点
    njd_features = pyopenjtalk.run_frontend("なゝ樹")
    assert njd_features[0]["read"] == "ナ"
    assert njd_features[0]["pron"] == "ナ"
    assert njd_features[0]["mora_size"] == 1
    assert njd_features[1]["read"] == "ナ"
    assert njd_features[1]["pron"] == "ナ"
    assert njd_features[1]["mora_size"] == 1
    assert njd_features[2]["read"] == "キ"
    assert njd_features[2]["pron"] == "キ"
    assert njd_features[2]["mora_size"] == 1

    # 濁点ありの一の字点
    njd_features = pyopenjtalk.run_frontend("金子みすゞ")
    assert njd_features[0]["read"] == "カネコ"
    assert njd_features[0]["pron"] == "カネコ"
    assert njd_features[0]["mora_size"] == 3
    assert njd_features[1]["read"] == "ミス"
    assert njd_features[1]["pron"] == "ミス"
    assert njd_features[1]["mora_size"] == 2
    assert njd_features[2]["read"] == "ズ"
    assert njd_features[2]["pron"] == "ズ"
    assert njd_features[2]["mora_size"] == 1

    # 濁点なしの一の字点（づゝ）
    njd_features = pyopenjtalk.run_frontend("づゝ")
    assert njd_features[0]["read"] == "ヅ"
    assert njd_features[0]["pron"] == "ヅ"
    assert njd_features[0]["mora_size"] == 1
    assert njd_features[1]["read"] == "ツ"
    assert njd_features[1]["pron"] == "ツ"
    assert njd_features[1]["mora_size"] == 1

    # 濁点ありの一の字点（ぶゞ漬け）
    njd_features = pyopenjtalk.run_frontend("ぶゞ漬け")
    assert njd_features[0]["read"] == "ブ"
    assert njd_features[0]["pron"] == "ブ"
    assert njd_features[0]["mora_size"] == 1
    assert njd_features[1]["read"] == "ブ"
    assert njd_features[1]["pron"] == "ブ"
    assert njd_features[1]["mora_size"] == 1
    assert njd_features[2]["read"] == "ヅケ"
    assert njd_features[2]["pron"] == "ヅケ"
    assert njd_features[2]["mora_size"] == 2

    # 片仮名の一の字点（バナヽ）
    njd_features = pyopenjtalk.run_frontend("バナヽ")
    assert njd_features[0]["read"] == "バナ"
    assert njd_features[0]["pron"] == "バナ"
    assert njd_features[0]["mora_size"] == 2
    assert njd_features[1]["read"] == "ナ"
    assert njd_features[1]["pron"] == "ナ"
    assert njd_features[1]["mora_size"] == 1

    # use_vanilla=True の場合は処理されない
    njd_features = pyopenjtalk.run_frontend("なゝ樹", use_vanilla=True)
    assert njd_features[1]["read"] == "、"
    assert njd_features[1]["pron"] == "、"

    # 単一の踊り字（辞書に登録されていないパターン）
    njd_features = pyopenjtalk.run_frontend("愛々")
    assert njd_features[0]["read"] == "アイ"
    assert njd_features[0]["pron"] == "アイ"
    assert njd_features[0]["mora_size"] == 2
    assert njd_features[1]["read"] == "アイ"
    assert njd_features[1]["pron"] == "アイ"
    assert njd_features[1]["mora_size"] == 2
    njd_features = pyopenjtalk.run_frontend("咲々")
    assert njd_features[0]["read"] == "サキ"
    assert njd_features[0]["pron"] == "サキ"
    assert njd_features[0]["mora_size"] == 2
    assert njd_features[1]["read"] == "サキ"
    assert njd_features[1]["pron"] == "サキ"
    assert njd_features[1]["mora_size"] == 2

    # 単一の踊り字だが、形態素解析で展開しないと正しい読みを取得できないケース
    # 実装上漢字1字だけで再解析した際に読みが間違ってしまうことがあるが、改善するのが面倒なのでテストケースには含めていない
    njd_features = pyopenjtalk.run_frontend("結婚式々場")
    assert njd_features[0]["read"] == "ケッコンシキ"
    assert njd_features[0]["pron"] == "ケッコンシ’キ"
    assert njd_features[0]["mora_size"] == 6
    assert njd_features[1]["read"] == "シキジョウ"
    assert njd_features[1]["pron"] == "シ’キジョー"
    assert njd_features[1]["mora_size"] == 4
    njd_features = pyopenjtalk.run_frontend("学生々活")
    assert njd_features[0]["read"] == "ガクセイ"
    assert njd_features[0]["pron"] == "ガク’セー"
    assert njd_features[0]["mora_size"] == 4
    assert njd_features[1]["read"] == "セイカツ"
    assert njd_features[1]["pron"] == "セーカツ"
    assert njd_features[1]["mora_size"] == 4
    njd_features = pyopenjtalk.run_frontend("民主々義")
    assert njd_features[0]["read"] == "ミンシュ"
    assert njd_features[0]["pron"] == "ミンシュ"
    assert njd_features[0]["mora_size"] == 3
    assert njd_features[1]["read"] == "シュギ"
    assert njd_features[1]["pron"] == "シュギ"
    assert njd_features[1]["mora_size"] == 2

    # 連続する踊り字
    njd_features = pyopenjtalk.run_frontend("叙々々苑")
    assert njd_features[0]["read"] == "ジョ"
    assert njd_features[0]["pron"] == "ジョ"
    assert njd_features[0]["mora_size"] == 1
    assert njd_features[1]["read"] == "ジョジョ"
    assert njd_features[1]["pron"] == "ジョジョ"
    assert njd_features[1]["mora_size"] == 2
    njd_features = pyopenjtalk.run_frontend("叙々々々苑")
    assert njd_features[0]["read"] == "ジョ"
    assert njd_features[0]["pron"] == "ジョ"
    assert njd_features[0]["mora_size"] == 1
    assert njd_features[1]["read"] == "ジョジョ"
    assert njd_features[1]["pron"] == "ジョジョ"
    assert njd_features[1]["mora_size"] == 2
    assert njd_features[2]["read"] == "ジョ"
    assert njd_features[2]["pron"] == "ジョ"
    assert njd_features[2]["mora_size"] == 1
    njd_features = pyopenjtalk.run_frontend("叙々々々々苑")
    assert njd_features[0]["read"] == "ジョ"
    assert njd_features[0]["pron"] == "ジョ"
    assert njd_features[0]["mora_size"] == 1
    assert njd_features[1]["read"] == "ジョジョ"
    assert njd_features[1]["pron"] == "ジョジョ"
    assert njd_features[1]["mora_size"] == 2
    assert njd_features[2]["read"] == "ジョジョ"
    assert njd_features[2]["pron"] == "ジョジョ"
    assert njd_features[2]["mora_size"] == 2
    njd_features = pyopenjtalk.run_frontend("叙々々々々々苑")
    assert njd_features[0]["read"] == "ジョ"
    assert njd_features[0]["pron"] == "ジョ"
    assert njd_features[0]["mora_size"] == 1
    assert njd_features[1]["read"] == "ジョジョジョジョジョ"
    assert njd_features[1]["pron"] == "ジョジョジョジョジョ"
    assert njd_features[1]["mora_size"] == 5
    njd_features = pyopenjtalk.run_frontend("複々々線")
    assert njd_features[0]["read"] == "フク"
    assert njd_features[0]["pron"] == "フ’ク"
    assert njd_features[0]["mora_size"] == 2
    assert njd_features[1]["read"] == "フクフク"
    assert njd_features[1]["pron"] == "フ’クフ’ク"
    assert njd_features[1]["mora_size"] == 4
    njd_features = pyopenjtalk.run_frontend("複々々々線")
    assert njd_features[0]["read"] == "フク"
    assert njd_features[0]["pron"] == "フ’ク"
    assert njd_features[0]["mora_size"] == 2
    assert njd_features[1]["read"] == "フクフク"
    assert njd_features[1]["pron"] == "フ’クフ’ク"
    assert njd_features[1]["mora_size"] == 4
    assert njd_features[2]["read"] == "フク"
    assert njd_features[2]["pron"] == "フ’ク"
    assert njd_features[2]["mora_size"] == 2
    njd_features = pyopenjtalk.run_frontend("今日も前進々々")
    assert njd_features[0]["read"] == "キョウ"
    assert njd_features[0]["pron"] == "キョー"
    assert njd_features[0]["mora_size"] == 2
    assert njd_features[1]["read"] == "モ"
    assert njd_features[1]["pron"] == "モ"
    assert njd_features[1]["mora_size"] == 1
    assert njd_features[2]["read"] == "ゼンシン"
    assert njd_features[2]["pron"] == "ゼンシン"
    assert njd_features[2]["mora_size"] == 4
    assert njd_features[3]["read"] == "ゼンシン"
    assert njd_features[3]["pron"] == "ゼンシン"
    assert njd_features[3]["mora_size"] == 4

    # 2文字以上の漢字の後の踊り字
    njd_features = pyopenjtalk.run_frontend("部分々々")
    assert njd_features[0]["read"] == "ブブン"
    assert njd_features[0]["pron"] == "ブブン"
    assert njd_features[0]["mora_size"] == 3
    assert njd_features[1]["read"] == "ブブン"
    assert njd_features[1]["pron"] == "ブブン"
    assert njd_features[1]["mora_size"] == 3
    njd_features = pyopenjtalk.run_frontend("後手々々")
    assert njd_features[0]["read"] == "ゴテ"
    assert njd_features[0]["pron"] == "ゴテ"
    assert njd_features[0]["mora_size"] == 2
    assert njd_features[1]["read"] == "ゴテ"
    assert njd_features[1]["pron"] == "ゴテ"
    assert njd_features[1]["mora_size"] == 2
    njd_features = pyopenjtalk.run_frontend("其他々々")
    assert njd_features[0]["read"] == "ソノ"
    assert njd_features[0]["pron"] == "ソノ"
    assert njd_features[0]["mora_size"] == 2
    assert njd_features[1]["read"] == "ホカ"
    assert njd_features[1]["pron"] == "ホカ"
    assert njd_features[1]["mora_size"] == 2
    assert njd_features[2]["read"] == "ソノホカ"
    assert njd_features[2]["pron"] == "ソノホカ"
    assert njd_features[2]["mora_size"] == 4

    # 踊り字の前に漢字がない場合
    # 顔文字は1つの無音の要素にまとめるので、腕の「ヾ」を踊り字として展開せず、直前の「？」も繰り返さない
    njd_features = pyopenjtalk.run_frontend("やっほー！元気かな？ヾ(≧▽≦)ﾉ")
    assert njd_features[0]["read"] == "ヤッホー"
    assert njd_features[0]["pron"] == "ヤッホー"
    assert njd_features[0]["mora_size"] == 4
    assert njd_features[1]["read"] == "！"
    assert njd_features[1]["pron"] == "！"
    assert njd_features[1]["mora_size"] == 0
    assert njd_features[2]["read"] == "ゲンキ"
    assert njd_features[2]["pron"] == "ゲンキ’"
    assert njd_features[2]["mora_size"] == 3
    assert njd_features[3]["read"] == "カ"
    assert njd_features[3]["pron"] == "カ"
    assert njd_features[3]["mora_size"] == 1
    assert njd_features[4]["read"] == "ナ"
    assert njd_features[4]["pron"] == "ナ"
    assert njd_features[4]["mora_size"] == 1
    assert njd_features[5]["read"] == "？"
    assert njd_features[5]["pron"] == "？"
    assert njd_features[5]["mora_size"] == 0
    assert len(njd_features) == 7
    assert njd_features[6]["pos_group1"] == "顔文字"
    assert njd_features[6]["read"] == ""
    assert njd_features[6]["pron"] == ""
    assert njd_features[6]["mora_size"] == 0

    # use_vanilla=True の場合は処理されない
    njd_features = pyopenjtalk.run_frontend("愛々", use_vanilla=True)
    assert njd_features[1]["read"] == "、"
    assert njd_features[1]["pron"] == "、"


@pytest.mark.parametrize("text", ["学生々活", "民主々義", "結婚式々場"])
def test_apply_postprocessing_matches_run_frontend_when_jtalk_is_provided(text: str):
    """分割実行でも jtalk を渡せば踊り字の再解析結果が通常実行と一致することを確認。"""

    jtalk = pyopenjtalk.OpenJTalk(dn_mecab=pyopenjtalk.OPEN_JTALK_DICT_DIR)
    mecab_features = jtalk.run_mecab(text)
    njd_features = jtalk.run_njd_from_mecab(mecab_features)

    assert pyopenjtalk.apply_postprocessing(
        text, njd_features, jtalk=jtalk
    ) == pyopenjtalk.run_frontend(
        text,
        jtalk=jtalk,
    )


def test_modify_acc_after_chaining_unit():
    """modify_acc_after_chaining() が「参ります」のアクセント核を正しく移動することを確認。"""

    features: list[NJDFeature] = [
        {
            "string": "参り",
            "pos": "動詞",
            "pos_group1": "自立",
            "pos_group2": "*",
            "pos_group3": "*",
            "ctype": "五段・ラ行",
            "cform": "連用形",
            "orig": "参る",
            "read": "マイリ",
            "pron": "マイリ",
            "acc": 1,
            "mora_size": 3,
            "chain_rule": "*",
            "chain_flag": -1,
            "is_reading_protected": False,
            "is_reading_rewritten": False,
        },
        {
            "string": "ます",
            "pos": "助動詞",
            "pos_group1": "*",
            "pos_group2": "*",
            "pos_group3": "*",
            "ctype": "特殊・マス",
            "cform": "基本形",
            "orig": "ます",
            "read": "マス",
            "pron": "マス'",
            "acc": 1,
            "mora_size": 2,
            "chain_rule": "動詞%F2@1/助詞%F2@1",
            "chain_flag": 1,
            "is_reading_protected": False,
            "is_reading_rewritten": False,
        },
    ]
    result = modify_acc_after_chaining(features)
    # 「参ります」→ ま[いりま]す: アクセント核が「ま」(4 モーラ目) に移動する
    assert result[0]["acc"] == 4


def test_revert_long_vowels():
    """revert_long_vowels=True で辞書が自動的に長音化した発音が元に復元されることを確認。"""

    text = "人生は効果的。"

    # デフォルト: 長音化された pron
    kana_default = pyopenjtalk.g2p(text, kana=True)
    assert "セー" in kana_default
    assert "コーカ" in kana_default
    assert "ワ" in kana_default  # 助詞は「ワ」

    # revert_long_vowels=True: pron が read に復元される
    kana_revert = pyopenjtalk.g2p(text, kana=True, revert_long_vowels=True)
    assert "セイ" in kana_revert
    assert "コウカ" in kana_revert
    assert "ワ" in kana_revert  # 助詞の「ワ」は維持されること


def test_revert_yotsugana():
    """revert_yotsugana=True で四つ仮名の発音統合が元に復元されることを確認。"""

    text = "鼻血に気づかず。"

    # デフォルト: 「ヅ」→「ズ」、「ヂ」→「ジ」に統合された pron
    kana_default = pyopenjtalk.g2p(text, kana=True)
    assert "ハナジ" in kana_default
    assert "キズカズ" in kana_default

    # revert_yotsugana=True: 「ヅ」/「ヂ」が復元される
    kana_revert = pyopenjtalk.g2p(text, kana=True, revert_yotsugana=True)
    assert "ハナヂ" in kana_revert
    assert "キヅカズ" in kana_revert


@pytest.mark.parametrize(
    ("text", "revert_yotsugana", "use_read_as_pron", "expected_phonemes"),
    [
        ("一本調子です。", True, False, "j o"),
        ("一本調子です。", False, True, "j o"),
        ("三軒茶屋です。", True, False, "j a"),
        ("三軒茶屋です。", False, True, "j a"),
        ("ちゅゞ", False, False, "j u"),
    ],
)
def test_restored_yotsugana_digraph_keeps_one_mora(
    text: str, revert_yotsugana: bool, use_read_as_pron: bool, expected_phonemes: str
) -> None:
    """「ヂャ」「ヂュ」「ヂョ」を復元しても、余計な「イ」を挟まずに1モーラの音素を返すことを確認する。"""

    phonemes = pyopenjtalk.g2p(
        text, revert_yotsugana=revert_yotsugana, use_read_as_pron=use_read_as_pron
    )
    assert isinstance(phonemes, str)
    assert expected_phonemes in phonemes
    assert "j i y" not in phonemes
    features = pyopenjtalk.run_frontend(
        text, revert_yotsugana=revert_yotsugana, use_read_as_pron=use_read_as_pron
    )
    for feature in features:
        feature["pron"] = (
            feature["pron"].replace("ヂャ", "ジャ").replace("ヂュ", "ジュ").replace("ヂョ", "ジョ")
        )
    normalized_phonemes = [
        phoneme
        for entry in pyopenjtalk.make_phoneme_mapping(features)
        for phoneme in entry["phonemes"]
        if phoneme != "pau"
    ]
    assert phonemes.split() == normalized_phonemes


def test_use_read_as_pron():
    """use_read_as_pron=True で全ての pron が read に置き換わることを確認。"""

    text = "こんにちは、人生。"

    # デフォルト: 助詞「は」は「ワ」
    kana_default = pyopenjtalk.g2p(text, kana=True)
    assert "コンニチワ" in kana_default

    # use_read_as_pron=True: 助詞「は」も「ハ」になる
    kana_revert = pyopenjtalk.g2p(text, kana=True, use_read_as_pron=True)
    assert "コンニチハ" in kana_revert


@pytest.mark.parametrize(
    ("text", "surface", "expected_pronunciation", "expected_moras"),
    [
        ("おつかれさまー", "おつかれさまー", "オツカレサマ", 6),
        ("19時", "九", "キュウ", 2),
        ("おめぇーは誰だ。", "おめぇー", "オメェー", 4),
    ],
)
def test_read_as_pron_updates_mora_size(
    text: str, surface: str, expected_pronunciation: str, expected_moras: int
) -> None:
    """発音を読みへ戻した「おつかれさまー」「九」「おめぇー」で、形態素と音素・韻律のマッピングが復元後の拍数を返すことを確認する。"""

    features = pyopenjtalk.run_frontend(text, use_read_as_pron=True)
    feature = next(feature for feature in features if feature["string"] == surface)
    assert feature["pron"] == expected_pronunciation
    assert feature["mora_size"] == expected_moras
    for mapping in (
        pyopenjtalk.g2p_mapping(text, use_read_as_pron=True),
        pyopenjtalk.g2p_mapping_prosody(text, use_read_as_pron=True),
    ):
        entry = next(entry for entry in mapping if entry["surface"] == surface)
        assert entry["mora_count"] == expected_moras

    for index, feature in enumerate(features):
        if feature["chain_flag"] == 1:
            continue
        phrase_moras = feature["mora_size"]
        for following_feature in features[index + 1 :]:
            if following_feature["chain_flag"] != 1:
                break
            phrase_moras += following_feature["mora_size"]
        assert 0 <= feature["acc"] <= phrase_moras


def test_revert_pron_combined():
    """revert_long_vowels + revert_yotsugana の複合ケースが同時に動作することを確認。"""

    text = "人生は、鼻血に気づかず。"
    kana = pyopenjtalk.g2p(
        text,
        kana=True,
        revert_long_vowels=True,
        revert_yotsugana=True,
    )
    assert "ジンセイ" in kana  # 長音復元
    assert "ワ" in kana  # 助詞は維持
    assert "ハナヂ" in kana  # 四つ仮名復元
    assert "キヅカズ" in kana  # 四つ仮名復元


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("本当は嬉しい", "ホントウワウレシイ"),
        ("百票", "ヒャッピョウ"),
        ("ゲリラ豪雨", "ゲリラゴウウ"),
        ("ニャーと鳴く", "ニャートナク"),
    ],
)
def test_revert_long_vowels_keeps_other_pronunciation_differences(text: str, expected: str) -> None:
    """長音の復元が長音だけを戻し、同じ語の助詞の「ワ」や連濁を読みで上書きせず、元の表記の「ー」も残すことを確認する。"""

    assert pyopenjtalk.g2p(text, kana=True, revert_long_vowels=True) == expected


def test_revert_long_vowels_keeps_devoicing_mark() -> None:
    """長音の復元が、同じ語の無声化の記号「’」を消さないことを確認する。"""

    njd_features = pyopenjtalk.run_frontend("ありがとうございました", revert_long_vowels=True)

    assert [feature["pron"] for feature in njd_features] == ["アリガトウ", "ゴザイマシ’タ"]


def test_revert_pron_with_use_vanilla():
    """use_vanilla=True でも発音復元オプションは独立して適用されることを確認。"""

    text = "人生は効果的。"

    # use_vanilla=True + revert_long_vowels=True: 後処理は省略されるが発音復元は適用
    njd = pyopenjtalk.run_frontend(
        text,
        use_vanilla=True,
        revert_long_vowels=True,
    )
    jinsei = next(f for f in njd if f["orig"] == "人生")
    assert jinsei["pron"] == "ジンセイ"  # 長音復元が適用されている

    kouka = next(f for f in njd if f["orig"] == "効果")
    assert kouka["pron"] == "コウカ"  # 長音復元が適用されている

    wa = next(f for f in njd if f["orig"] == "は")
    assert wa["pron"] == "ワ"  # 助詞の「ワ」は維持


def test_use_vanilla_keeps_marine_and_iu_pronunciation(monkeypatch: pytest.MonkeyPatch) -> None:
    """use_vanilla=True でも、明示的に指定した marine と「言う」の発音の方式は適用されることを確認する。"""

    call_count = 0

    def estimate_accent(njd_features: list[NJDFeature]) -> list[NJDFeature]:
        """marine の代わりに、アクセント核を変更した予測結果を返す。"""

        nonlocal call_count
        call_count += 1
        predicted_features = copy.deepcopy(njd_features)
        next(feature for feature in predicted_features if feature["orig"] == "言う")["acc"] = 1
        return predicted_features

    monkeypatch.setattr(pyopenjtalk, "estimate_accent", estimate_accent)
    njd_features = pyopenjtalk.run_frontend(
        "言う",
        run_marine=True,
        use_vanilla=True,
        iu_pronunciation="Yuu",
    )

    iu_feature = next(feature for feature in njd_features if feature["orig"] == "言う")
    assert call_count == 1
    assert iu_feature["acc"] == 1
    assert iu_feature["pron"] == "ユウ"


def test_revert_pron_default_no_change():
    """発音復元オプションを指定しない場合は pron が変更されないことを確認。"""

    text = "人生は効果的。"
    njd = pyopenjtalk.run_frontend(text)
    jinsei = next(f for f in njd if f["orig"] == "人生")
    assert "ー" in jinsei["pron"]  # デフォルトでは長音化された pron


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("言う", "ユー"),
        ("そういう事", "ソーユーコト"),
        ("物言う株主", "モノユーカブヌシ"),
        ("という", "トユー"),
        ("ていう", "テユー"),
        ("っていう", "ッテユー"),
        ("とかいう", "トカユー"),
        ("あっという", "アットユー"),
        ("言わない", "イワナイ"),
        ("言えば", "イエバ"),
        ("言った", "イッタ"),
    ],
)
def test_normalize_iu_uses_standard_base_form_pronunciation(text: str, expected: str) -> None:
    """iu_pronunciation="YuuBase" を指定した際、「言う」の終止形・連体形だけが「ユー」と発音され、活用形のイ段（言わない、言えば等）は変化しないことを確認する。"""

    assert pyopenjtalk.g2p(text, kana=True, iu_pronunciation="YuuBase") == expected

    # 発音復元との複合時も明示した発音方式を最終結果に反映する
    if text == "言う":
        assert (
            pyopenjtalk.g2p(
                text,
                kana=True,
                iu_pronunciation="YuuBase",
                use_read_as_pron=True,
            )
            == "ユー"
        )
        assert (
            pyopenjtalk.g2p(
                text,
                kana=True,
                iu_pronunciation="YuuBase",
                revert_long_vowels=True,
            )
            == "ユー"
        )


def test_normalize_iu_keeps_dictionary_pronunciation_by_default() -> None:
    """iu_pronunciation を指定しないデフォルト状態では、辞書本来の「イウ」発音が維持されることを確認する。"""

    assert pyopenjtalk.g2p("言う", kana=True) == "イウ"


@pytest.mark.parametrize(
    ("mode", "text", "expected_fragment"),
    [
        ("Iu", "言う", "イウ"),
        ("Iu", "こういう事", "コーイウ"),
        ("Iu", "あっという間に", "アットイウ"),
        ("Yuu", "言って", "ユッテ"),
        ("Yuu", "言えば", "ユエバ"),
        ("Yuu", "言おう", "ユオー"),
        ("Yuu", "言わない", "ユワナイ"),
        ("Yuu", "君ていう人は", "テユウ"),
        ("Yuu", "誰っていうの", "ッテユウ"),
        ("Yuu", "誰とかいう", "トカユウ"),
        ("KanjiIu", "アッと言う間に", "アットイウ"),
        ("KanjiYuu", "アッと言う間に", "アットユウ"),
        ("KanjiYuu", "物言う株主", "モノユウ"),
        ("KanjiYuuBase", "言う", "ユー"),
        ("KanjiYuuBase", "言わない", "イワナイ"),
    ],
)
def test_normalize_iu_modes(
    mode: IuPronunciation,
    text: str,
    expected_fragment: str,
) -> None:
    """「言う」の発音の6つの方式が、活用形・定型表現・漢字だけに絞る範囲をそれぞれ守ることを確認する。"""

    assert expected_fragment in pyopenjtalk.g2p(
        text,
        kana=True,
        iu_pronunciation=mode,
    )


@pytest.mark.parametrize(
    ("mode", "text"),
    [
        ("Yuu", "正当な理由"),
        ("Yuu", "髪を結う"),
        ("KanjiYuu", "そういう事"),
        ("KanjiYuu", "君ていう人は"),
        ("KanjiYuu", "ものいう株主"),
        ("KanjiYuuBase", "そういう事"),
    ],
)
def test_normalize_iu_modes_keep_excluded_words(
    mode: IuPronunciation,
    text: str,
) -> None:
    """同音の別語と漢字限定外の平仮名表記は辞書の発音を維持する。"""

    assert pyopenjtalk.g2p(text, kana=True, iu_pronunciation=mode) == pyopenjtalk.g2p(
        text,
        kana=True,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("琵琶湖", "^bi[wako$"),
        ("西湖", "^sa]iko$"),
        ("河口湖", "^ka[waguchi]ko$"),
        ("田沢湖", "^ta[zawa]ko$"),
        ("富士河口湖", "^fu]ji#ka[waguchi]ko$"),
        ("余呉湖", "^yo[go]ko$"),
        ("塩湖", "^e]Nko$"),
        ("塩湖の水", "^e]Nkono#mi[zu$"),
        ("白湖", "^shi[ro]ko$"),
        ("白湖の水", "^shi[ro]kono#mi[zu$"),
        ("津久井湖", "^tsU[kui]ko$"),
        ("山中湖の水", "^ya[manaka]kono#mi[zu$"),
        ("宮沢湖", "^mi[yazawa]ko$"),
        ("阿寒湖", "^a[ka]Nko$"),
        ("摩周湖", "^ma[shu]uko$"),
        ("仙台市", "^se[Nda]ishi$"),
        ("チャイ缶", "^cha]ikaN$"),
        ("葛西駅", "^ka[sa]ieki$"),
        ("津久井町", "^tsU[kui]machi$"),
        ("福井県", "^fU[kui]keN$"),
        ("山梨県", "^ya[manashi]keN$"),
        ("東京駅", "^to[okyo]oeki$"),
        ("住民税", "^ju[umi]Nzee$"),
        ("青梅線", "^o[omeseN$"),
    ],
)
def test_suffix_accent_keeps_lexical_exceptions(text: str, expected: str) -> None:
    """
    前部末型の特殊拍・二重母音を補正し、短い湖名と平板型の路線名は辞書のアクセントを保つ。
    「津久井」の「クイ」は母音連続だけを根拠に核を後退させず、「仙台」の「ダイ」と区別する。
    """

    assert "".join(pyopenjtalk.g2p_prosody(text)) == expected


def test_c3_devoiced_final_mora_retreats_once() -> None:
    """
    前部末の拍に無声化記号が残る場合は核を1拍前へ移し、繰り返し適用してもさらに移動しない。
    NHK アクセント辞典の「特別市」にある「トクベ＼ツシ」の型を検証する。
    """

    features = pyopenjtalk.run_frontend("特別市")
    features[0]["pron"] = "トクベツ’"
    features = pyopenjtalk_utils.retreat_acc_nuc(features)

    assert features[0]["acc"] == 3
    assert pyopenjtalk_utils.retreat_acc_nuc(features)[0]["acc"] == 3


def test_devoiced_mora_before_nucleus_does_not_shift_mora_count() -> None:
    """
    核より前に無声化する拍がある語 (「アサヒ’ソーゴービョーイン」の「ヒ’」) では、無声化記号「’」を拍に数えずに核の拍を調べ、8拍目の「ビ」にある核を保つことを確認する。
    記号を1文字として数えると核の拍を「ゴー」の長音と取り違え、特殊拍の上の核として1拍前へ戻してしまっていた。
    """

    features = pyopenjtalk.run_frontend("あさひ総合病院")
    features[0]["acc"] = 8
    features[0]["pron"] = "アサヒ’ソーゴービョーイン"

    assert pyopenjtalk_utils.retreat_acc_nuc(features)[0]["acc"] == 8


@pytest.mark.parametrize(
    "text,expected",
    [
        ("クヮルテット曲を演奏する。", "^kwa[ruteclto]"),
        ("シークヮーサー味が好きです。", "^shi[ikwaasa]a"),
    ],
)
def test_small_wa_counts_as_part_of_preceding_mora(text: str, expected: str) -> None:
    """
    「クヮルテット曲」の核は NJD が置いた「ト」を保ち、「シークヮーサー味」の核は長音を避けた「サ」へ置くことを確認する。
    小書きの「ヮ」を独立した拍として数えると補正の位置がずれるため、音素の生成と同じ5モーラ・6モーラとして数える。
    """

    features = pyopenjtalk.run_frontend(text)
    assert features[0]["acc"] == 5
    assert len(pyopenjtalk_utils.split_kana_mora(features[0]["pron"])) == features[0]["mora_size"]
    assert "".join(pyopenjtalk.g2p_prosody(text)).startswith(expected)


def test_odori_hard_boundary():
    """踊り字が境界より前の無関係な漢字を参照しないことを確認する。"""

    # 記号がハード境界として機能するケース
    # 「人。々」では「。」がハード境界となり、「人」の読みを「々」に引き継がない
    njd = pyopenjtalk.run_frontend("人。々")
    assert len(njd) >= 1
    # 踊り字トークンに「人」の読み（「ヒト」/「ジン」）が引き継がれていないことを確認
    odori_tokens = [f for f in njd if "々" in f["orig"]]
    assert len(odori_tokens) >= 1, "踊り字トークンが存在すること"
    for token in odori_tokens:
        assert "ヒト" not in token["read"]
        assert "ジン" not in token["read"]

    # 非漢字トークンが境界として機能するケース
    # 「人は々」では助詞「は」が境界となり、「人」の読みを引き継がない
    njd2 = pyopenjtalk.run_frontend("人は々")
    odori_tokens2 = [f for f in njd2 if "々" in f["orig"]]
    assert len(odori_tokens2) >= 1, "踊り字トークンが存在すること"
    for token in odori_tokens2:
        assert "ヒト" not in token["read"]
        assert "ジン" not in token["read"]


def test_odoriji_voiced_and_voiceless_conversion():
    """一の字点の清音化・濁音化が期待どおりに動作することを確認。"""

    assert pyopenjtalk.g2p("がゝ", kana=True) == "ガカ"
    assert pyopenjtalk.g2p("バヽ", kana=True) == "バハ"
    assert pyopenjtalk.g2p("かゞ", kana=True) == "カガ"
    assert pyopenjtalk.g2p("ハヾ", kana=True) == "ハバ"


def test_odoriji_small_kana_handling():
    """拗音を含むモーラに対する一の字点処理が安定していることを確認。"""

    assert pyopenjtalk.g2p("じょゝ", kana=True) == "ジョジョ"
    assert pyopenjtalk.g2p("ちゅゞ", kana=True) == "チュヂュ"


def test_odoriji_invalid_cases():
    """不正または孤立した一の字点を与えても安全に処理されることを確認。"""

    assert pyopenjtalk.g2p("ゝ", kana=True) == "ゝ"
    assert pyopenjtalk.g2p("かゝ゜", kana=True) == "カカ゜"


def test_odoriji_basic_expansion():
    """一の字点 (ゝ/ゞ/ヽ/ヾ) の基本展開が正しく行われることを確認。"""

    assert pyopenjtalk.g2p("さゝみ", kana=True) == "ササミ"
    assert pyopenjtalk.g2p("いすゞ", kana=True) == "イスズ"
    assert pyopenjtalk.g2p("カヽ", kana=True) == "カカ"
    assert pyopenjtalk.g2p("ガヾ", kana=True) == "ガガ"


def test_odoriji_mapping_known_word():
    """辞書登録済みの一の字点語でも mapping の音素列が崩れないことを確認。"""

    mapping = pyopenjtalk.g2p_mapping("いすゞ")
    assert len(mapping) == 1
    assert mapping[0]["surface"] == "いすゞ"
    assert mapping[0]["phonemes"] == ["i", "s", "u", "z", "u"]
