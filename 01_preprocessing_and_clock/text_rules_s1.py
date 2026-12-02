# -*- coding: utf-8 -*-
"""Clause-level reading of diagnosis and history text.

Evidence grades are assigned later. They are not disease labels.
否认糖尿病 in 既往史 is a negated history clause, not a diagnosis.
妊娠合并糖尿病 is not read as GDM.
"""

from __future__ import annotations

import re

GDM_RE = re.compile(r"(?<![A-Za-z])GDM(?![A-Za-z])")
PGDM_RE = re.compile(r"(?<![A-Za-z])PGDM(?![A-Za-z])")
PPROM_RE = re.compile(r"(?<![A-Za-z])PPROM(?![A-Za-z])", re.IGNORECASE)
SLE_RE = re.compile(r"(?<![A-Za-z])SLE(?![A-Za-z])")
T2_RE = re.compile(r"(?:(?:2|２|Ⅱ|II|二)\s*型糖尿病|T2DM)")
T1_RE = re.compile(r"(?:(?:1|１|Ⅰ|I|一)\s*型糖尿病|T1DM)")
TOKEN_RE = re.compile(r"否认|排除|未见|未发现|没有|无明显|既往有|曾有|(?<![无])有")
NEGATION_TOKENS = {"否认", "排除", "未见", "未发现", "没有", "无明显"}
SUSPECT_MARKS = ("可能", "待排", "疑似", "可疑", "？", "?")


def governing_negated(before: str) -> bool:
    stripped = before.rstrip()
    if stripped.endswith("无") and not stripped.endswith("无痛"):
        return True
    matches = list(TOKEN_RE.finditer(before))
    if not matches:
        return False
    return matches[-1].group() in NEGATION_TOKENS


def keyword_negated(clause: str, keyword: str) -> bool:
    index = clause.find(keyword)
    if index < 0:
        return False
    return governing_negated(clause[:index])


def regex_negated(clause: str, match: re.Match) -> bool:
    return governing_negated(clause[: match.start()])


def iter_clauses(text) -> list[str]:
    if text is None:
        return []
    raw = str(text).strip()
    if raw == "" or raw.lower() == "nan":
        return []
    clauses = []
    for part in re.split(r"[。；;\n]+", raw):
        for bit in re.split(r"(?=(?<!\d)\d{1,2}[.、．])", part):
            bit = bit.strip(" ，,、")
            if bit:
                clauses.append(bit)
    return clauses


def _suspected(clause: str) -> bool:
    return any(mark in clause for mark in SUSPECT_MARKS)


def _blank_matches(text: str, regex: re.Pattern) -> str:
    chars = list(text)
    for match in regex.finditer(text):
        for index in range(match.start(), match.end()):
            chars[index] = " "
    return "".join(chars)


def parse_clause(clause: str, field_kind: str) -> set[str]:
    flags: set[str] = set()
    suspected = _suspected(clause)
    history = field_kind == "history"
    current_in_history = history and any(token in clause for token in ("本次", "此次"))

    def add_gdm() -> None:
        if history and not current_in_history:
            flags.add("gdm_history")
        elif suspected:
            flags.add("gdm_suspected_text")
        else:
            flags.add("gdm_text")

    def add_pregestational() -> None:
        if suspected and not history:
            flags.add("pregestational_suspected")
        else:
            flags.add("pregestational_text")

    def add_unspecified() -> None:
        if suspected and not history:
            flags.add("dm_suspected_text")
        else:
            flags.add("dm_unspecified")

    clause_wo = _blank_matches(clause, PGDM_RE)
    for match in PGDM_RE.finditer(clause):
        if not regex_negated(clause, match):
            add_pregestational()

    t2_hits = []
    for match in T2_RE.finditer(clause_wo):
        t2_hits.append((match.start(), match.end()))
        if not regex_negated(clause_wo, match):
            if suspected and not history:
                flags.add("t2_suspected")
            else:
                flags.add("t2")
                flags.add("pregestational_text")
    chars = list(clause_wo)
    for start, end in t2_hits:
        for index in range(start, end):
            chars[index] = " "
    clause_t1 = "".join(chars)
    for match in T1_RE.finditer(clause_t1):
        if not regex_negated(clause_t1, match):
            if suspected and not history:
                flags.add("t1_suspected")
            else:
                flags.add("t1")
                flags.add("pregestational_text")

    for phrase in ("孕前糖尿病", "妊娠前糖尿病", "糖尿病病史", "既往糖尿病"):
        if phrase in clause and not keyword_negated(clause, phrase):
            add_pregestational()

    if "显性糖尿病" in clause and not keyword_negated(clause, "显性糖尿病"):
        if suspected and not history:
            flags.add("overt_suspected")
        else:
            flags.add("overt_text")

    if "妊娠期糖尿病" in clause and not keyword_negated(clause, "妊娠期糖尿病"):
        add_gdm()

    for match in GDM_RE.finditer(clause_wo):
        if not regex_negated(clause_wo, match):
            add_gdm()

    if "妊娠合并糖尿病" in clause and not keyword_negated(clause, "妊娠合并糖尿病"):
        add_unspecified()

    bare = clause
    for phrase in (
        "妊娠期糖尿病",
        "妊娠合并糖尿病",
        "孕前糖尿病",
        "妊娠前糖尿病",
        "糖尿病病史",
        "既往糖尿病",
        "显性糖尿病",
        "糖尿病家族史",
        "家族糖尿病",
        "1型糖尿病",
        "2型糖尿病",
        "１型糖尿病",
        "２型糖尿病",
        "Ⅰ型糖尿病",
        "Ⅱ型糖尿病",
        "一型糖尿病",
        "二型糖尿病",
    ):
        bare = bare.replace(phrase, "")
    bare = PGDM_RE.sub(" ", bare)
    bare = T1_RE.sub(" ", bare)
    bare = T2_RE.sub(" ", bare)
    if "糖尿病" in bare and not keyword_negated(bare, "糖尿病"):
        if history and not current_in_history:
            flags.add("pregestational_text")
        else:
            add_unspecified()

    postpartum = "产后" in clause and "产前" not in clause

    def add_pe() -> None:
        if suspected and not history:
            flags.add("preeclampsia_suspected")
        elif postpartum:
            flags.add("postpartum_preeclampsia")
        else:
            flags.add("preeclampsia_text")

    pe_phrases = ("子痫前期", "先兆子痫", "重度子痫")
    pe_indexes = [clause.find(phrase) for phrase in pe_phrases if phrase in clause]
    if pe_indexes and not governing_negated(clause[: min(pe_indexes)]):
        if "并发" in clause or "叠加" in clause:
            flags.add("superimposed_text")
            flags.add("chronic_hypertension_text")
        add_pe()

    rest = clause.replace("子痫前期", "").replace("先兆子痫", "").replace("重度子痫", "")
    if "子痫" in rest and not keyword_negated(rest, "子痫"):
        if suspected and not history:
            flags.add("eclampsia_suspected")
        else:
            flags.add("eclampsia")
            if postpartum:
                flags.add("postpartum_preeclampsia")

    upper = clause.upper()
    if "HELLP" in upper or "溶血肝酶" in clause:
        hellp_negated = ("HELLP" in upper and governing_negated(upper[: upper.find("HELLP")])) or (
            "溶血肝酶" in clause and keyword_negated(clause, "溶血肝酶")
        )
        if not hellp_negated:
            flags.add("hellp")

    if "妊娠期高血压疾病" in clause and not keyword_negated(clause, "妊娠期高血压疾病"):
        flags.add("hdp_suspected_text" if suspected else "hdp_unspecified_text")
    elif "妊娠期高血压" in clause and not keyword_negated(clause, "妊娠期高血压"):
        past_history = history and not current_in_history and any(token in clause for token in ("前次", "既往", "史"))
        if past_history:
            flags.add("prior_pregnancy_hdp")
        elif suspected:
            flags.add("gestational_hypertension_suspected")
        elif postpartum:
            flags.add("postpartum_preeclampsia")
        else:
            flags.add("gestational_hypertension_text")

    if "妊高症" in clause and not keyword_negated(clause, "妊高症"):
        flags.add("hdp_suspected_text" if suspected else "hdp_unspecified_text")

    for phrase in ("慢性高血压", "原发性高血压", "孕前高血压", "高血压病"):
        if phrase in clause and not keyword_negated(clause, phrase):
            if suspected and not history:
                flags.add("chronic_hypertension_suspected")
            else:
                flags.add("chronic_hypertension_text")

    if history and "高血压病史" in clause and not keyword_negated(clause, "高血压病史"):
        flags.add("chronic_hypertension_text")

    if history and any(token in clause for token in ("前次妊娠", "既往妊娠")) and "高血压" in clause:
        if not keyword_negated(clause, "高血压"):
            flags.add("prior_pregnancy_hdp")

    if not history:
        bare_h = clause
        for phrase in (
            "妊娠期高血压疾病",
            "妊娠期高血压",
            "慢性高血压",
            "原发性高血压",
            "孕前高血压",
            "高血压病",
            "高血压家族史",
            "家族高血压",
        ):
            bare_h = bare_h.replace(phrase, "")
        if "高血压" in bare_h and not keyword_negated(bare_h, "高血压") and not postpartum:
            flags.add("hdp_suspected_text" if suspected else "hdp_unspecified_text")

    if "人工破膜" in clause and not keyword_negated(clause, "人工破膜"):
        flags.add("artificial_rupture_text")
    if any(phrase in clause for phrase in ("自然破膜", "自发破膜")) and not keyword_negated(clause, "破膜"):
        flags.add("spontaneous_rupture_text")
    pprom_hit = ("未足月胎膜早破" in clause and not keyword_negated(clause, "未足月胎膜早破")) or any(
        not regex_negated(clause, match) for match in PPROM_RE.finditer(clause)
    )
    if pprom_hit:
        flags.add("preterm_prom_text")
    elif "足月胎膜早破" in clause and not keyword_negated(clause, "足月胎膜早破"):
        flags.add("term_prom_text")
    elif "胎膜早破" in clause and not keyword_negated(clause, "胎膜早破"):
        flags.add("prom_text")

    def add_phrase(phrase: str, flag: str) -> None:
        if phrase in clause and not keyword_negated(clause, phrase):
            if flag == "heart_disease" and "胎儿" in clause:
                return
            flags.add(flag)

    add_phrase("多囊", "pcos")
    add_phrase("子宫肌瘤", "uterine_fibroids")
    for phrase in ("子宫畸形", "纵隔子宫", "双角子宫", "双子宫"):
        add_phrase(phrase, "uterine_malformation")
    add_phrase("红斑狼疮", "sle")
    if any(not regex_negated(clause, match) for match in SLE_RE.finditer(clause)):
        flags.add("sle")
    add_phrase("抗磷脂", "aps")
    add_phrase("肾病综合征", "nephrotic_syndrome")
    add_phrase("肾盂肾炎", "acute_pyelonephritis")
    for phrase in ("慢性肾病", "慢性肾炎", "肾功能不全", "慢性肾脏病"):
        add_phrase(phrase, "chronic_kidney_disease")
    add_phrase("心脏病", "heart_disease")
    for phrase in ("乙肝", "肝炎"):
        add_phrase(phrase, "hepatitis")
    for phrase in ("宫颈锥切", "宫颈环扎", "宫颈手术", "LEEP", "leep"):
        add_phrase(phrase, "prior_cervical_surgery")
    add_phrase("吸烟", "smoking")
    add_phrase("抽烟", "smoking")
    add_phrase("饮酒", "alcohol_use")
    add_phrase("酗酒", "alcohol_use")

    if not history and "糖尿病" in clause and keyword_negated(clause, "糖尿病"):
        flags.add("diagnosis_field_dm_denial")
    if not history and "高血压" in clause and keyword_negated(clause, "高血压"):
        flags.add("diagnosis_field_hdp_denial")
    return flags


def parse_document(text, field_kind: str) -> set[str]:
    flags: set[str] = set()
    for clause in iter_clauses(text):
        flags |= parse_clause(clause, field_kind)
    return flags
