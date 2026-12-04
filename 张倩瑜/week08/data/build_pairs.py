# -*- coding: utf-8 -*-
"""
Credit Risk Data Lineage · 去重 + 依赖 配对语料生成器

依据 GPT 分享（公开代码库 / FIBO 语义 / OpenLineage 血缘模型）与 week07 schema，
合成 pairwise 匹配数据，格式对齐课件 AFQMC：
  {"sentence1","sentence2","label","task","pair_type"}

任务：
  - dedup：跨系统字段/方法/类是否业务等价（Semantic Matching）
  - dependency：上下游是否存在真实业务/代码依赖（Dependency Discovery）

不均衡：正例约 30%（对齐课件「不均衡必须看 F1(正例)」）。

用法：
  python data/build_pairs.py
  python data/build_pairs.py --train_n 10000 --test_n 1000 --pos_rate 0.30 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "lineage_match"

# ── 概念库（FIBO 风格业务概念 + 风控代码命名）──────────────────────────────

CONCEPTS = [
    {
        "id": "ead",
        "fibo": "LoanOrCredit.ExposureAtDefault",
        "aliases": [
            "EAD", "exposure_at_default", "ExposureAtDefault", "ead_amount",
            "TOTAL_CREDIT_EXPOSURE", "credit_exposure_amt", "EAD_IRB",
        ],
        "defs": [
            "Exposure at default under IRB for drawn and undrawn facilities",
            "Regulatory EAD used in credit RWA aggregation",
            "Outstanding exposure expected at the moment of default",
        ],
        "formula": "drawn_balance + undrawn_commitment * CCF",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "ccf",
        "fibo": "LoanOrCredit.CreditConversionFactor",
        "aliases": [
            "CCF", "credit_conversion_factor", "CCF_lookup", "undrawn_ccf",
            "CREDIT_CONV_FACTOR", "ccf_weight",
        ],
        "defs": [
            "Credit conversion factor applied to undrawn commitments",
            "Regulatory CCF from product lookup tables for EAD",
            "Share of unused limit assumed drawn at default",
        ],
        "formula": "lookup(product, rating) -> ccf",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "lgd",
        "fibo": "LoanOrCredit.LossGivenDefault",
        "aliases": [
            "LGD", "loss_given_default", "LGD_downturn", "lgd_rate",
            "LOSS_GIVEN_DEFAULT", "downturn_lgd",
        ],
        "defs": [
            "Loss given default after collateral recovery",
            "Downturn LGD used in IRB capital",
            "Expected loss severity conditional on default",
        ],
        "formula": "1 - recovery_rate * (1 - haircut)",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "pd",
        "fibo": "LoanOrCredit.ProbabilityOfDefault",
        "aliases": [
            "PD", "probability_of_default", "pd_ttc", "PD_term_structure",
            "PROB_DEFAULT", "one_year_pd",
        ],
        "defs": [
            "Through-the-cycle probability of default",
            "One-year PD from rating grade mapping",
            "Default likelihood used in ECL Stage allocation",
        ],
        "formula": "rating_to_pd(grade, tenor)",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "ecl",
        "fibo": "LoanOrCredit.ExpectedCreditLoss",
        "aliases": [
            "ECL", "Expected_Credit_Loss", "Stage2_ECL", "ecl_ifrs9",
            "EXPECTED_CREDIT_LOSS", "lifetime_ecl",
        ],
        "defs": [
            "IFRS9 expected credit loss across Stage 1/2/3",
            "Lifetime ECL under macroeconomic scenarios",
            "PD * LGD * EAD discounted expected loss",
        ],
        "formula": "PD * LGD * EAD * discount",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "rwa_credit",
        "fibo": "LoanOrCredit.RiskWeightedAssets",
        "aliases": [
            "RWA_Credit", "credit_rwa", "IRB_capital", "RWA_IRB",
            "CREDIT_RWA", "risk_weighted_assets_credit",
        ],
        "defs": [
            "Credit risk weighted assets under IRB",
            "Capital charge base from EAD, PD and LGD",
            "Aggregated credit RWA for COREP C07",
        ],
        "formula": "K(PD,LGD) * 12.5 * EAD",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "cva",
        "fibo": "Derivative.CreditValuationAdjustment",
        "aliases": [
            "CVA_charge", "cva_ba", "DFCVaR", "CVA", "credit_valuation_adj",
        ],
        "defs": [
            "Basic Approach CVA capital charge",
            "Credit valuation adjustment on OTC derivatives",
            "Counterparty credit risk adjustment to fair value",
        ],
        "formula": "sum_w_i * EAD_i * maturity_factor",
        "domain": "cva_risk",
        "product": "otc",
    },
    {
        "id": "sa_ccr_ead",
        "fibo": "Derivative.CounterpartyExposure",
        "aliases": [
            "SA_CCR_EAD", "counterparty_exposure", "CCR_EAD",
            "total_counterparty_exposure", "SA_CCR_exposure",
        ],
        "defs": [
            "SA-CCR exposure at default for OTC derivatives",
            "Counterparty credit exposure after netting and collateral",
            "Alpha * (RC + PFE) under SA-CCR",
        ],
        "formula": "1.4 * (replacement_cost + potential_future_exposure)",
        "domain": "counterparty_credit",
        "product": "otc",
    },
    {
        "id": "drawn_balance",
        "fibo": "LoanOrCredit.OutstandingBalance",
        "aliases": [
            "drawn_balance", "outstanding_balance", "utilized_amount",
            "DRAWN_AMT", "current_balance",
        ],
        "defs": [
            "Currently drawn amount on the facility",
            "Outstanding loan balance at reporting date",
            "Utilized portion of the credit limit",
        ],
        "formula": "sum(disbursements) - sum(repayments)",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "undrawn",
        "fibo": "LoanOrCredit.UndrawnCommitment",
        "aliases": [
            "undrawn_commitment", "unused_limit", "available_commitment",
            "UNDRAWN_AMT", "facility_undrawn",
        ],
        "defs": [
            "Undrawn portion of the committed facility",
            "Available but unused credit limit",
            "Commitment minus drawn balance",
        ],
        "formula": "facility_limit - drawn_balance",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "collateral",
        "fibo": "Collateral.HaircutAdjustedValue",
        "aliases": [
            "collateral_haircut", "collateral_value", "haircut_adj_collateral",
            "COLLATERAL_AMT", "secured_value",
        ],
        "defs": [
            "Collateral value after regulatory haircut",
            "Secured recovery base for LGD estimation",
            "Market value of collateral net of haircut",
        ],
        "formula": "market_value * (1 - haircut)",
        "domain": "credit_risk",
        "product": "loan",
    },
    {
        "id": "var",
        "fibo": "MarketRisk.ValueAtRisk",
        "aliases": [
            "VaR_99", "historical_var", "Stressed_VaR", "market_var",
            "VALUE_AT_RISK", "var_1d_99",
        ],
        "defs": [
            "One-day 99% historical Value-at-Risk",
            "Market risk VaR from PnL vector",
            "Stressed VaR over regulatory window",
        ],
        "formula": "percentile(historical_PnL_vector, 0.01)",
        "domain": "market_risk",
        "product": "trading",
    },
    {
        "id": "es_frtb",
        "fibo": "MarketRisk.ExpectedShortfall",
        "aliases": [
            "ES_97_5", "expected_shortfall", "FRTB_ES", "IMCC",
            "EXPECTED_SHORTFALL", "es_frtb",
        ],
        "defs": [
            "FRTB expected shortfall at 97.5%",
            "Liquidity-horizon scaled ES for IMCC",
            "Tail average loss beyond VaR for market risk",
        ],
        "formula": "mean(PnL | PnL < VaR_97_5) * lh_scale",
        "domain": "market_risk",
        "product": "trading",
    },
    {
        "id": "sbm",
        "fibo": "MarketRisk.SensitivityBasedMethod",
        "aliases": [
            "FRTB_SBM_charge", "SBM_delta", "IR_Delta_risk", "GIRR_Curvature",
            "SBM_CHARGE", "sbm_capital",
        ],
        "defs": [
            "FRTB SA sensitivity-based method capital",
            "Delta / vega / curvature aggregated SBM charge",
            "Bucketed risk-factor sensitivities capital",
        ],
        "formula": "aggregate(delta, vega, curvature, corr)",
        "domain": "market_risk",
        "product": "trading",
    },
]

METHODS = [
    {
        "id": "calc_ead_irb",
        "names": ["calc_ead_irb", "computeEAD", "ead_calculator.run", "CalculateExposureAtDefault"],
        "inputs": ["drawn_balance", "undrawn", "ccf"],
        "output": "ead",
        "code": "return drawn + undrawn * ccf",
        "lang": "python",
        "system": "CreditRiskEngine",
    },
    {
        "id": "calc_ead_alt",
        "names": ["build_ead_snapshot", "EADService.compute", "irb_ead_pipeline"],
        "inputs": ["drawn_balance", "undrawn", "ccf"],
        "output": "ead",
        "code": "ead = utilized + unused * conversion_factor",
        "lang": "java",
        "system": "IRB_Capital_Hub",
    },
    {
        "id": "sa_ccr",
        "names": ["run_sa_ccr", "computeSaCcrEad", "SA_CCR.exposure"],
        "inputs": ["sa_ccr_ead"],  # self-ref placeholder; real inputs below
        "output": "sa_ccr_ead",
        "code": "return 1.4 * (RC + PFE)",
        "lang": "python",
        "system": "CounterpartyExposureEngine",
        "real_inputs": ["replacement_cost", "potential_future_exposure"],
    },
    {
        "id": "run_ecl",
        "names": ["run_ecl_ifrs9", "computeLifetimeECL", "IFRS9Engine.ecl"],
        "inputs": ["pd", "lgd", "ead"],
        "output": "ecl",
        "code": "return pd * lgd * ead * df",
        "lang": "python",
        "system": "IFRS9_Engine",
    },
    {
        "id": "agg_rwa",
        "names": ["aggregate_rwa_credit", "CreditRWA.aggregate", "build_corep_c07"],
        "inputs": ["ead", "pd", "lgd"],
        "output": "rwa_credit",
        "code": "return K(pd,lgd) * 12.5 * ead",
        "lang": "sql",
        "system": "Regulatory_Reporting_Hub",
    },
    {
        "id": "lgd_down",
        "names": ["compute_lgd_downturn", "DownturnLGD.calc", "lgd_engine"],
        "inputs": ["collateral"],
        "output": "lgd",
        "code": "return 1 - recovery * (1 - haircut)",
        "lang": "python",
        "system": "CreditRiskEngine",
    },
    {
        "id": "pd_ttc",
        "names": ["estimate_pd_ttc", "PDMapper.map", "rating_to_pd"],
        "inputs": ["pd"],
        "output": "pd",
        "code": "return rating_curve[grade]",
        "lang": "python",
        "system": "Rating_Engine",
        "real_inputs": ["rating_grade"],
    },
    {
        "id": "hist_var",
        "names": ["calc_var_historical", "HistoricalVaR.compute", "var_engine"],
        "inputs": ["var"],
        "output": "var",
        "code": "return percentile(pnl, 0.01)",
        "lang": "java",
        "system": "MarketRiskEngine",
        "real_inputs": ["historical_PnL_vector"],
    },
    {
        "id": "frtb_es",
        "names": ["compute_es_frtb", "FRTB_ES.run", "imcc_builder"],
        "inputs": ["es_frtb"],
        "output": "es_frtb",
        "code": "return mean_tail(pnl) * lh",
        "lang": "python",
        "system": "FRTB_Engine",
        "real_inputs": ["historical_PnL_vector"],
    },
    {
        "id": "sbm_delta",
        "names": ["run_sbm_delta", "SBM.aggregate", "girr_bucket_charge"],
        "inputs": ["sbm"],
        "output": "sbm",
        "code": "return bucket_corr(delta_sens)",
        "lang": "python",
        "system": "FRTB_Cube",
        "real_inputs": ["risk_factor_sensitivities"],
    },
]

DATASETS = [
    ("loan_book_snapshot", "LOS_Core", "crd_exposure_mart"),
    ("facility_limit", "LOS_Core", "crd_exposure_mart"),
    ("macro_scenario_table", "EDW_Risk", "ecl_run_output"),
    ("yield_curve_EOD", "Bloomberg_BPIPE", "mkt_risk_factor_store"),
    ("position_inventory", "Murex", "pnl_attrib_cube"),
    ("CDS_spread_curve", "Refinitiv_Elektron", "xva_engine_out"),
    ("frtb_sensitivity_store", "FRTB_Engine", "FRTB_Cube"),
    ("counterparty_master", "Calypso", "Risk_Data_Mart"),
]

REPORT_FIELDS = [
    ("COREP_C07_RWA", "rwa_credit"),
    ("FINREP_F18_NPE", "ecl"),
    ("BCBS239_KDE_EAD", "ead"),
    ("FRTB_IMA_IMCC", "es_frtb"),
    ("FRTB_SA_SBM", "sbm"),
    ("ICAAP_credit_capital", "rwa_credit"),
]

# 业务上真实依赖（concept_id -> upstream concept_ids）
DEPENDENCIES = {
    "ead": ["drawn_balance", "undrawn", "ccf"],
    "undrawn": ["drawn_balance"],  # via facility_limit conceptually; keep simple
    "lgd": ["collateral"],
    "ecl": ["pd", "lgd", "ead"],
    "rwa_credit": ["ead", "pd", "lgd"],
    "sa_ccr_ead": [],  # isolated hard case vs ead
    "cva": ["sa_ccr_ead"],
    "var": [],
    "es_frtb": ["var"],
    "sbm": [],
}

# 故意不成对的「同公式不同产品」硬负例
HARD_NEG_PAIRS = [
    ("ead", "sa_ccr_ead"),  # 同叫 exposure，贷款 EAD ≠ OTC SA-CCR
    ("ecl", "cva"),
    ("var", "es_frtb"),
    ("rwa_credit", "sbm"),
    ("pd", "lgd"),
]


def _concept_by_id(cid: str) -> dict:
    for c in CONCEPTS:
        if c["id"] == cid:
            return c
    raise KeyError(cid)


def _card_field(
    rng: random.Random,
    concept: dict,
    system: str | None = None,
    style: str = "full",
    alias: str | None = None,
) -> str:
    alias = alias or rng.choice(concept["aliases"])
    definition = rng.choice(concept["defs"])
    system = system or rng.choice(
        ["CreditRiskEngine", "IRB_Capital_Hub", "IFRS9_Engine", "CounterpartyExposureEngine",
         "Risk_Data_Mart", "Regulatory_Reporting_Hub", "LOS_Core", "Murex"]
    )
    # 刻意拆成不同视角，降低正例词面重叠（逼模型学语义而非抄 FIBO 字符串）
    styles = {
        "code": [
            f"{system}.{alias} = {concept['formula']}",
            f"def get_{alias.lower()}(...):  # {system}\n    return {concept['formula']}",
            f"SELECT {alias} FROM {system.lower()}_mart; -- calc {concept['formula']}",
        ],
        "business": [
            f"Supervisor FAQ: what does this risk measure represent? {definition}.",
            f"Business glossary entry: {definition}.",
            f"Model inventory blurb: {definition}.",
        ],
        "fibo": [
            f"Ontology link {concept['fibo']} realized as column {alias} on {system}.",
            f"FIBO concept {concept['fibo']} ↔ warehouse field {alias}.",
        ],
        "openlineage": [
            f"OpenLineage Dataset{{namespace={system}, name={alias}, product={concept['product']}}}",
            f"Dataset facet name={alias} namespace={system} desc=\"{definition[:60]}\"",
        ],
        "full": [
            f"[{system}] field `{alias}` :: {definition}. formula={concept['formula']}.",
            f"Column {alias} in {system}: {definition}. Calc: {concept['formula']}.",
        ],
    }
    pool = styles.get(style) or styles["full"]
    return rng.choice(pool)


def _card_method(rng: random.Random, method: dict) -> str:
    name = rng.choice(method["names"])
    out = _concept_by_id(method["output"])
    in_ids = method.get("real_inputs") or method["inputs"]
    # real_inputs may not be concept ids
    in_names = []
    for iid in in_ids:
        try:
            in_names.append(rng.choice(_concept_by_id(iid)["aliases"]))
        except KeyError:
            in_names.append(iid)
    templates = [
        f"[{method['system']}/{method['lang']}] method `{name}` reads ({', '.join(in_names)}) and writes {rng.choice(out['aliases'])}. body: {method['code']}.",
        f"Procedure {name}: inputs={in_names}; output={out['aliases'][0]}; logic=`{method['code']}`; owner={method['system']}.",
        f"Job {method['system']}.{name} (OpenLineage): inputs={in_names}; outputs=[{out['aliases'][0]}]; code=`{method['code']}`.",
    ]
    return rng.choice(templates)


def _card_dependency(rng: random.Random, down_id: str, up_id: str, positive: bool) -> tuple[str, str]:
    down = _concept_by_id(down_id)
    up = _concept_by_id(up_id)
    d_alias = rng.choice(down["aliases"])
    u_alias = rng.choice(up["aliases"])
    if positive:
        # 正例：一侧只描述下游业务，一侧只描述上游代码输入，避免两侧同时出现 depends on
        s1_tmpls = [
            f"Downstream metric `{d_alias}`: {rng.choice(down['defs'])}.",
            f"We need to explain how {d_alias} is formed in {down['domain']}.",
            f"Report consumers read {d_alias} ({down['product']} book).",
        ]
        s2_tmpls = [
            f"Producer job consumes `{u_alias}` and applies `{down['formula']}` before writing the measure.",
            f"Code path: inputs include {u_alias}; transform `{down['formula']}`.",
            f"OpenLineage input facet lists {u_alias} for the job that materializes the downstream KDE.",
        ]
    else:
        s1_tmpls = [
            f"Metric `{d_alias}` under {down['product']} scope: {rng.choice(down['defs'])}.",
            f"Field {d_alias} sits in the {down['domain']} mart.",
        ]
        s2_tmpls = [
            f"Nearby warehouse column `{u_alias}` ({up['domain']}) is refreshed in the same batch window.",
            f"Ops note: {u_alias} and {d_alias} appear on one monitoring screen for {up['product']}/{down['product']}.",
            f"Reference data team owns `{u_alias}`; risk reporting team owns `{d_alias}`.",
        ]
    return rng.choice(s1_tmpls), rng.choice(s2_tmpls)


def _make_dedup_pos(rng: random.Random) -> dict:
    # 正例：同一概念，两侧用不同视角（code vs business），减少字面捷径
    if rng.random() < 0.65:
        c = rng.choice(CONCEPTS)
        style_a, style_b = rng.sample(["code", "business", "fibo", "openlineage"], 2)
        # 正例两侧强制不同别名，避免靠同一字段名作弊
        a1, a2 = rng.sample(c["aliases"], 2) if len(c["aliases"]) >= 2 else (c["aliases"][0], c["aliases"][0])
        s1 = _card_field(rng, c, system="SystemA_CreditRisk", style=style_a, alias=a1)
        s2 = _card_field(rng, c, system="SystemB_IRBHub", style=style_b, alias=a2)
        pair_type = "field_field"
    else:
        by_out = {}
        for m in METHODS:
            by_out.setdefault(m["output"], []).append(m)
        candidates = [ms for ms in by_out.values() if len(ms) >= 2]
        if candidates and rng.random() < 0.7:
            ms = rng.choice(candidates)
            m1, m2 = rng.sample(ms, 2)
        else:
            m1 = rng.choice(METHODS)
            m2 = m1
        s1 = _card_method(rng, m1)
        # 另一侧只留业务描述，削弱 method 名重叠
        out = _concept_by_id(m2["output"])
        s2 = (
            f"Downstream producer in {m2['system']}: emits "
            f"{rng.choice(out['aliases'])} meaning '{rng.choice(out['defs'])}'. "
            f"Logic sketch: {m2['code']}."
        )
        pair_type = "method_method"
    return {
        "sentence1": s1,
        "sentence2": s2,
        "label": 1,
        "task": "dedup",
        "pair_type": pair_type,
    }


def _make_dedup_neg(rng: random.Random) -> dict:
    # 难负例优先：共享 exposure/loss/risk 等词，但业务不等价
    if rng.random() < 0.55:
        a, b = rng.choice(HARD_NEG_PAIRS)
        c1, c2 = _concept_by_id(a), _concept_by_id(b)
        # 两侧都用 business 风格，词面更像
        s1 = _card_field(rng, c1, system="SystemA_CreditRisk", style="business")
        s2 = _card_field(rng, c2, system="SystemB_CCR", style="business")
        pair_type = "hard_neg_field"
    elif rng.random() < 0.5:
        c1, c2 = rng.sample(CONCEPTS, 2)
        s1 = _card_field(rng, c1, style=rng.choice(["code", "business", "full"]))
        s2 = _card_field(rng, c2, style=rng.choice(["code", "business", "full"]))
        pair_type = "field_field"
    else:
        m1, m2 = rng.sample(METHODS, 2)
        while m1["output"] == m2["output"] and rng.random() < 0.8:
            m1, m2 = rng.sample(METHODS, 2)
        s1 = _card_method(rng, m1)
        s2 = _card_method(rng, m2)
        pair_type = "method_method"
    return {
        "sentence1": s1,
        "sentence2": s2,
        "label": 0,
        "task": "dedup",
        "pair_type": pair_type,
    }


def _make_dep_pos(rng: random.Random) -> dict:
    downs = [d for d, ups in DEPENDENCIES.items() if ups]
    down = rng.choice(downs)
    up = rng.choice(DEPENDENCIES[down])
    s1, s2 = _card_dependency(rng, down, up, positive=True)
    # also inject OpenLineage / report style occasionally
    if rng.random() < 0.25:
        ds, src, tgt = rng.choice(DATASETS)
        s1 = f"Curated table `{tgt}` is the serving layer for risk packs."
        s2 = f"Ingestion job pulls `{ds}` out of {src} before publishing {tgt}."
    elif rng.random() < 0.2:
        field, src_concept = rng.choice(REPORT_FIELDS)
        c = _concept_by_id(src_concept)
        s1 = f"Regulatory cell {field} must be explained to supervisors for {c['domain']}."
        s2 = f"Assembler reads {rng.choice(c['aliases'])} when filling {field}."
    return {
        "sentence1": s1,
        "sentence2": s2,
        "label": 1,
        "task": "dependency",
        "pair_type": "dependency_edge",
    }


def _make_dep_neg(rng: random.Random) -> dict:
    # 难负例：与正例共用「消费/写入」话术，但实体对不是真依赖（防词面捷径）
    ids = [c["id"] for c in CONCEPTS]
    if rng.random() < 0.5:
        down, up = rng.choice(HARD_NEG_PAIRS)
        pair_type = "hard_neg_dep"
    else:
        down, up = rng.sample(ids, 2)
        if up in DEPENDENCIES.get(down, []):
            up = rng.choice([x for x in ids if x not in DEPENDENCIES.get(down, []) and x != down])
        pair_type = "dependency_edge"
    # 故意走 positive=True 模板，制造虚假依赖陈述
    s1, s2 = _card_dependency(rng, down, up, positive=True)
    return {
        "sentence1": s1,
        "sentence2": s2,
        "label": 0,
        "task": "dependency",
        "pair_type": pair_type,
    }


def _sample_one(rng: random.Random, positive: bool) -> dict:
    # ~55% dedup, ~45% dependency
    if rng.random() < 0.55:
        return _make_dedup_pos(rng) if positive else _make_dedup_neg(rng)
    return _make_dep_pos(rng) if positive else _make_dep_neg(rng)


def build_split(n: int, pos_rate: float, seed: int, split: str) -> list[dict]:
    rng = random.Random(seed)
    n_pos = int(round(n * pos_rate))
    n_neg = n - n_pos
    rows = []
    for _ in range(n_pos):
        rows.append(_sample_one(rng, True))
    for _ in range(n_neg):
        rows.append(_sample_one(rng, False))
    rng.shuffle(rows)
    for i, r in enumerate(rows):
        r["id"] = f"{split}_{i:05d}"
        r["split"] = split
    return rows


def dump_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def stats(rows: list[dict]) -> dict:
    n = len(rows)
    n_pos = sum(1 for r in rows if r["label"] == 1)
    by_task = {}
    for r in rows:
        by_task.setdefault(r["task"], {"n": 0, "pos": 0})
        by_task[r["task"]]["n"] += 1
        by_task[r["task"]]["pos"] += int(r["label"] == 1)
    return {
        "n": n,
        "pos": n_pos,
        "neg": n - n_pos,
        "pos_rate": round(n_pos / n, 4) if n else 0,
        "by_task": {
            k: {**v, "pos_rate": round(v["pos"] / v["n"], 4) if v["n"] else 0}
            for k, v in by_task.items()
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_n", type=int, default=10000)
    ap.add_argument("--val_n", type=int, default=1000)
    ap.add_argument("--test_n", type=int, default=1000)
    ap.add_argument("--pos_rate", type=float, default=0.30)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    train = build_split(args.train_n, args.pos_rate, args.seed, "train")
    val = build_split(args.val_n, args.pos_rate, args.seed + 1, "val")
    test = build_split(args.test_n, args.pos_rate, args.seed + 2, "test")

    dump_jsonl(OUT / "train.jsonl", train)
    dump_jsonl(OUT / "validation.jsonl", val)
    dump_jsonl(OUT / "test.jsonl", test)

    summary = {
        "sources": [
            "GPT share: LendingClub/IFRS9/RiskEngine code concepts",
            "FIBO-style semantic types as Ground Truth reference",
            "OpenLineage Job/Dataset/edge wording",
            "week07 credit/market risk lineage schema entities",
        ],
        "pos_rate_target": args.pos_rate,
        "train": stats(train),
        "validation": stats(val),
        "test": stats(test),
    }
    (OUT / "stats.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
