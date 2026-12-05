from typing import Any, Literal, TypeAlias

from typing_extensions import TypedDict


# ONNX Runtime の実行プロバイダの指定 (プロバイダ名か、プロバイダ名とオプションの辞書の組)
## モデルの読み込み関数が共有し、追加依存なしに実行時の型ヒントの解決 (typing.get_type_hints()) から参照できるようにここへ置く
ONNXProvider: TypeAlias = str | tuple[str, dict[str, Any]]
# Unicode 正規化方式
NormalizeMode: TypeAlias = Literal["None", "NFC", "NFKC"]
# 「言う」や「という」などの定型表現に含まれる「イウ」を、どう発音するかの方式
IuPronunciation: TypeAlias = Literal["Iu", "Yuu", "KanjiIu", "KanjiYuu", "YuuBase", "KanjiYuuBase"]
# 形態素の読みをどこで決めたか (既定辞書の最良経路、ユーザー辞書の行、tsqyomi の判定、後処理の規則)
ReadingSource: TypeAlias = Literal["Dictionary", "UserDictionary", "Tsqyomi", "Rule"]
# 韻律付きのマッピングで、各モーラが高いか低いか
ProsodyPitch: TypeAlias = Literal["Low", "High"]
# g2p_prosody() のピッチ表記方式
ProsodyFormat: TypeAlias = Literal["Default", "Prefix", "Numeric"]
# 韻律の区切りの種類 (アクセント句の境界、短ポーズ、疑問、感嘆)
ProsodicMarkerKind: TypeAlias = Literal[
    "AccentPhraseBoundary",
    "Pause",
    "Interrogative",
    "Exclamatory",
]


class ProsodicPhone(TypedDict):
    """
    高低の情報を持つ通常の音素。
    """

    kind: Literal["Phoneme"]  # 通常音素を表す固定値
    phoneme: str  # OpenJTalk 音素
    pitch: ProsodyPitch | None  # 属するモーラの高低 (未知語と空白はモーラがないので None)


class ProsodicMarker(TypedDict):
    """
    アクセント句の境界か、句読点から来た韻律の記号。
    """

    kind: ProsodicMarkerKind  # アクセント句境界、短ポーズ、疑問符、感嘆符の区分


ProsodicPhoneme: TypeAlias = ProsodicPhone | ProsodicMarker


class NJDFeature(TypedDict):
    """
    OpenJTalk の形態素解析結果・アクセント推定結果を表す型。
    """

    string: str  # 表層形
    pos: str  # 品詞
    pos_group1: str  # 品詞細分類1
    pos_group2: str  # 品詞細分類2
    pos_group3: str  # 品詞細分類3
    ctype: str  # 活用型
    cform: str  # 活用形
    orig: str  # 原形
    read: str  # 読み
    pron: str  # 発音形式
    acc: int  # アクセント核位置 (0: 平板型, 1-n: n番目のモーラにアクセント核)
    # acc: chain_flag=1 で前の語と連結された場合、アクセント句の先頭語の acc が
    ## chain_rule に基づいて句全体のアクセント核位置に更新される
    ## (先頭語以外の acc は更新されないので、句全体の核位置は先頭語の acc を参照する)
    mora_size: int  # モーラ数
    chain_rule: str  # アクセント結合規則 (C1-C5/F1-F5/P1-P2 等)
    # chain_rule: njd_set_accent_type が chain_flag=1 のノードを連結する際に、
    ## 連結後のアクセント核位置をどう計算するかを決めるルール文字列
    ## 主なルール:
    ##   C1: 先頭モーラ数 + 後続語の acc（名詞結合用）
    ##   C2: 先頭モーラ数 + 1
    ##   C3: 先頭モーラ数
    ##   C4: 0（平板化）
    ##   F2: 先頭語が平板型の場合のみ先頭モーラ数 + add_type
    ##   P1/P2: 接頭語用の特殊ルール
    chain_flag: int  # アクセント句連結フラグ
    # chain_flag: njd_set_accent_phrase が品詞・活用に基づいて設定する
    ## -1: njd_set_accent_phrase がループの先頭ノードを処理しないため残る初期値。0 と同義
    ##  0: 新しいアクセント句の開始（前の語とは別のアクセント句）
    ##  1: 前の語と同じアクセント句に連結（助詞・助動詞・接尾語など）
    is_reading_protected: bool  # ユーザー辞書の読みを後段の読み補正から守るか
    is_reading_rewritten: bool  # 後処理の規則が読み (read) を書き換えたか
    # is_reading_rewritten: 読みを変えずに発音だけを書き換えた形態素 (外来語の表記の復元など) は含めない


class MeCabMorph(TypedDict):
    """
    MeCab の形態素解析結果。
    通常の run_mecab() が返す feature 文字列に加え、
    MeCab の Lattice ノードから取得した未知語フラグやコスト情報を含む。
    `char_span` は Lattice ノードの surface ポインタが sentence バッファ内のどこを指すかを Unicode 半開区間へ写した値。
    その座標系は `text2mecab()` による正規化後の本文であり、`g2p_mapping()` 呼び出し時の入力文とは表記が異なる場合がある。
    """

    surface: str  # 表層形
    features: list[str]  # MeCab feature 文字列の分割リスト（13 列目以降はカスタムフィールド）
    # features: 既知語は 12 列、未知語は 8 列（読み/発音/acc/chain_rule がない）
    char_span: tuple[int, int]  # `text2mecab()` による正規化後の本文上の半開区間
    pos_id: int  # 品詞 ID (pos-id.def で定義。品詞4分類による粗い分類で、文脈 ID とは別物)
    left_id: int  # 左文脈 ID (left-id.def で定義。連接コスト行列のインデックスとして使われる)
    right_id: int  # 右文脈 ID (right-id.def で定義。連接コスト行列のインデックスとして使われる)
    word_cost: int  # 単語コスト (辞書に登録されたコスト。低いほど出現しやすい)
    link_cost: int  # 直前ノードからこの形態素へ遷移する局所コスト (連接コストと単語コストを含む)
    node_cost: int  # BOS からこの形態素までの累積コスト (MeCab の最短経路計算後の値)
    is_unknown: bool  # MeCab が未知語と判定したか (stat == MECAB_UNK_NODE)
    is_ignored: bool  # OpenJTalk パイプラインで無視されるトークンか ("記号,空白")
    # 0 はシステム辞書、1..N は userdic の読込順、255 は未知語・制御ノード
    dictionary_index: int
    is_tsqyomi_selected: bool  # tsqyomi が既定の経路と違う読みを選んで差し替えた形態素か (use_tsqyomi=False では常に False)
    is_tsqyomi_target: bool  # tsqyomi の読み選択の対象か (診断の "applied" と同じ)


class MeCabNBestPath(TypedDict):
    """
    MeCab の n-best 候補1パス分の形態素解析結果。
    features は run_njd_from_mecab() に渡せるフィルタ済み feature 文字列で、
    morphs は候補パス内の全トークンを MeCabMorph と同じ詳細形式で保持する。
    """

    features: list[str]  # run_njd_from_mecab() に渡せる feature 文字列 ("記号,空白" は除外)
    morphs: list[MeCabMorph]  # 候補パス内の全トークン (記号,空白も含む)
    path_cost: int  # BOS を除く候補パス上の全ノード (EOS/EON 含む) の局所コスト合計。morphs の link_cost 合計とは一致しない


class MeCabLatticeCandidate(TypedDict):
    """
    `_mecab_node_to_cost_candidate()` / `analyze_mecab_candidates()` が Lattice 走査中に構築する内部候補ノード。
    `tsqyomi.types.CandidateNode` へ昇格する前段であり、公開 API には出ない。
    """

    surface: str  # 表層形
    features: list[str]  # MeCab feature 文字列の分割リスト（13 列目以降はカスタムフィールド）
    # features: 既知語は 12 列、未知語は 8 列（読み/発音/acc/chain_rule がない）
    char_span: tuple[int, int]  # MeCabMorph と同じ座標系 (MeCab 正規化本文上の半開区間)
    pos_id: int  # 品詞 ID (pos-id.def で定義。品詞4分類による粗い分類で、文脈 ID とは別物)
    left_id: int  # 左文脈 ID (left-id.def で定義。連接コスト行列のインデックスとして使われる)
    right_id: int  # 右文脈 ID (right-id.def で定義。連接コスト行列のインデックスとして使われる)
    word_cost: int  # 単語コスト (辞書に登録されたコスト。低いほど出現しやすい)
    is_unknown: bool  # MeCab が未知語と判定したか (stat == MECAB_UNK_NODE)
    is_ignored: bool  # OpenJTalk パイプラインで無視されるトークンか ("記号,空白")
    is_reading_protected: bool  # tsqyomi 差し替えから保護するユーザー辞書候補か
    # 0 はシステム辞書、1..N は userdic の読込順、255 は未知語・制御ノード
    dictionary_index: int
    local_replacement_cost: int | None  # 最良経路の外側を固定した差し替え経路費用
    left_boundary_cost: int | None  # 左外側最良経路ノードからこの候補への MeCab 連接コスト
    right_boundary_cost: int | None  # この候補から右外側最良経路ノードへの MeCab 連接コスト
    right_link_cost: int | None  # この候補から右外側最良経路ノードへの単語コストを含む MeCab 連接コスト # fmt: skip


class JPCommonMappingEntry(TypedDict):
    """
    Cython 側 `make_phoneme_mapping()` が JPCommon 走査前に構築する内部マッピング1件。
    `SurfacePhonemeMapping` より `features` / `is_unknown` / `is_ignored` が欠けており、Python 側 API には出ない。
    """

    surface: str  # NJD 後処理後の表層形
    phonemes: list[str]  # 対応する音素列
    pos: str  # 品詞
    pos_group1: str  # 品詞細分類1
    pos_group2: str  # 品詞細分類2
    pos_group3: str  # 品詞細分類3
    ctype: str  # 活用型
    cform: str  # 活用形
    orig: str  # 原形
    read: str  # 読み
    pron: str  # 発音形式
    accent_nucleus: int  # アクセント核位置 (0: 平板型, 1-n: n番目のモーラにアクセント核)
    mora_count: int  # モーラ数
    chain_rule: str  # アクセント結合規則 (C1-C5/F1-F5/P1-P2 等)
    chain_flag: int  # アクセント句連結フラグ
    is_reading_rewritten: bool  # 後処理の規則が読み (read) を書き換えたか (NJDFeature と同じ)


class SurfacePhonemeMapping(TypedDict):
    """
    形態素と対応する音素列のマッピング（未知語・無視トークン情報付き）。
    事実上 NJDFeature のスーパーセットとなっているが、意味明確化のため一部フィールドの名称を変更している。

    NOTE: MeCabMorph.is_ignored（記号や空白かどうかの判定）とは判定基準が異なる。
    MeCabMorph.is_ignored は、MeCab の feature に「記号,空白」が含まれているかで判定する。
    SurfacePhonemeMapping.is_ignored は、Cython で音素のマッピングを行った結果、対応する音素列が空なら True になる
    (Haqumei の map.phonemes.is_empty() と同じ判定ロジック)。
    つまり、記号や空白だけでなく、文頭にある 'ー' など音素が割り当てられないトークンも is_ignored=True になる。

    NOTE: char_span の座標系は make_phoneme_mapping() の呼び出し方で決まる。
    フィールド名は MeCabMorph.char_span と同じだが、MeCabMorph は MeCab 正規化本文上の半開区間を指す。
    g2p_mapping(text=...) は内部で morphs 付き make_phoneme_mapping() を呼ぶため、
    返る char_span は呼び出し元に渡した text 上の半開区間になる (表記差がある場合は射影する)。
    morphs 付きで make_phoneme_mapping() を直接呼んだ場合、caller_text を渡せばその文字列上の半開区間、
    省略すれば MeCab 正規化本文上の半開区間になる。
    morphs を省略した make_phoneme_mapping() では、NJD 後処理後の surface を先頭から連結した
    文字列上の半開区間になる。これは入力文の座標系ではない。

    NOTE: reading_source は、g2p を持たない音声合成へ読みを渡す呼び出し元が、形態素をそのまま渡すか、
    仮名に書き崩して渡すかを選ぶための材料で、その形態素の読みを最後に決めた段を表す。
    1つの形態素に複数の段が当たる場合は、後の段ほど優先して "Rule" > "Tsqyomi" > "UserDictionary" > "Dictionary" の順に1つを返す。
    呼び出し元は、"Rule" と "Tsqyomi" により、読みが辞書から変わった語を判別できる。
    "Rule" は後処理の規則 (前後の語で決まる読み、未知の漢字の読みの補完、踊り字の展開、
    「何」の読みの推定、Sudachi による読みの補正など) が読み (read) を書き換えた形態素で、読み保護により元の読みへ戻った形態素は含めない。
    外来語の表記の復元や無声化の記号の付け直しのように、読みを変えずに発音だけを書き換えた形態素は "Rule" にしない。
    "Tsqyomi" は tsqyomi が辞書の既定の経路と違う読みを選んで差し替えた形態素で、
    tsqyomi が判定しても既定の経路と同じ読みを選んだ形態素は含めない (tsqyomi の診断の "applied" より狭い)。
    is_tsqyomi_target は、tsqyomi が2つ以上の読み候補を比べて読みを選んだ形態素を示し、診断の "applied" と同じ範囲になる。
    既定と同じ読みを選んだ場合も True になるので、選ばれた読みを音声合成へ確実に指定したい呼び出し元は is_tsqyomi_target を使う。
    結合された形態素では、重なる入力のいずれかが対象なら True にする。
    tsqyomi を使わない呼び出しと、morphs を省略した make_phoneme_mapping() では False になる。
    "UserDictionary" はユーザー辞書の行から来た形態素、"Dictionary" はそれ以外の、既定辞書の最良経路の読みのままの形態素である。
    NJD の数詞処理が作る読み (位取りや助数詞の音便) は "Dictionary" とする。
    morphs を省略した make_phoneme_mapping() では、"Rule" と "Dictionary" だけを判定する。
    """

    surface: str  # NJD 後処理後の表層形
    phonemes: list[str]  # 対応する音素列
    features: list[str]  # MeCab feature 文字列の分割リスト（13 列目以降はカスタムフィールド）
    # features: 既知語は 12 列、未知語は 8 列（読み/発音/acc/chain_rule がない）
    ## make_phoneme_mapping() が morphs 付きで呼ばれた場合、アライメントで対応する MeCab morph の features を転写する
    ## morphs なしの場合や、数字正規化・踊り字展開で morph と NJD の surface が一致しない場合は空リスト
    char_span: tuple[int, int]  # 半開区間 [start, end)
    # char_span: morphs 省略時は NJD surface 連結文字列上の添字
    ## morphs 指定時は MeCab morph の char_span をアライメント結果に合わせて合成する
    ## caller_text を渡した場合は MeCab 座標から caller_text 上へ射影する
    ## 対応 morph を特定できない entry は (0, 0)
    # --- NJDFeature から取れるものと同一値 ---
    pos: str  # 品詞
    pos_group1: str  # 品詞細分類1
    pos_group2: str  # 品詞細分類2
    pos_group3: str  # 品詞細分類3
    ctype: str  # 活用型
    cform: str  # 活用形
    orig: str  # 原形
    read: str  # 読み
    pron: str  # 発音形式
    accent_nucleus: int  # アクセント核位置 (0: 平板型, 1-n: n番目のモーラにアクセント核)
    mora_count: int  # モーラ数
    chain_rule: str  # アクセント結合規則 (C1-C5/F1-F5/P1-P2 等)
    chain_flag: int  # アクセント句連結フラグ
    # --- 未知語・無視トークン情報 ---
    is_unknown: bool  # MeCab が未知語と判定したか
    is_ignored: bool  # OpenJTalk が音素を生成しなかったか（元の音素列が空）
    # --- 読みの出どころ ---
    reading_source: ReadingSource  # 読みを最後に決めた段 (優先順はクラスの NOTE を参照)
    is_tsqyomi_target: bool  # tsqyomi の読み選択の対象か (既定と同じ読みでも True)
    user_dictionary_path: str | None  # 形態素の行が来たユーザー辞書 (.dic) のパス (既定辞書の行や未知語は None) # fmt: skip
    # user_dictionary_path: reading_source が "Rule" や "Tsqyomi" でも、行がユーザー辞書から来ていればそのパスを返す


class SurfaceProsodyMapping(TypedDict):
    """
    表層形態素と韻律情報付き音素列のマッピング。

    `SurfacePhonemeMapping` と同じ表層・MeCab・NJD 情報を保持し、
    `phonemes` だけをピッチと境界情報を含む `ProsodicPhoneme` へ置き換える。
    """

    surface: str  # NJD 後処理後の表層形
    phonemes: list[ProsodicPhoneme]  # ピッチと韻律境界を付与した音素列
    features: list[str]  # MeCab feature 文字列の分割リスト
    char_span: tuple[int, int]  # 呼び出し元入力文上の半開区間
    pos: str  # 品詞
    pos_group1: str  # 品詞細分類1
    pos_group2: str  # 品詞細分類2
    pos_group3: str  # 品詞細分類3
    ctype: str  # 活用型
    cform: str  # 活用形
    orig: str  # 原形
    read: str  # 読み
    pron: str  # 発音形式
    accent_nucleus: int  # アクセント核位置
    mora_count: int  # モーラ数
    chain_rule: str  # アクセント結合規則
    chain_flag: int  # アクセント句連結フラグ
    is_unknown: bool  # MeCab が未知語と判定したか
    is_ignored: bool  # 元の詳細マッピングで無視する形態素と判定されたか
    reading_source: ReadingSource  # 読みを最後に決めた段 (SurfacePhonemeMapping と同じ)
    is_tsqyomi_target: bool  # tsqyomi の読み選択の対象か (SurfacePhonemeMapping と同じ)
    user_dictionary_path: str | None  # 形態素の行が来たユーザー辞書 (.dic) のパス


class UserDictionaryEntry(TypedDict):
    """
    OpenJTalk 用のユーザー辞書と読み保護の指定を表す型。
    """

    dic_path: str  # ユーザー辞書ファイル (.dic) のパス
    is_reading_protected: bool  # このユーザー辞書の読みを後段の読み補正から守るか
