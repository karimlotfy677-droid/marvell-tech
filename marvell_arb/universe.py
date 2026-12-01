"""Curated, labeled historical deal universe (Phase 1 seed set, NOT the full SEC universe).

Provenance policy
-----------------
* Every row except the active Marvell-Lumentum case is `curated_public_record_unverified_against_filing`:
  facts are well-known public-record facts entered by hand, NOT yet verified by parsing the
  filed merger agreement (that is Phase 2/3 of the spec). Anything not known with
  confidence is left null (blank) and explained in `notes`; nothing is guessed.
* Marvell-Lumentum is `verified_sec_filing`: terms were read directly from Marvell's
  8-K (Item 1.01) accession 0001193125-26-442717 filed 2026-11-02.
* `offer_price_per_share` is the headline CASH price per target share (USD) for
  cash deals only. Stock deals carry `exchange_ratio` (acquirer shares per target share);
  mixed deals carry whichever components are known. Implied value of stock consideration
  is deliberately NOT stored: it depends on the acquirer price at the as-of date.
* `announce_date` is the first public announcement date (calendar date, US).
  `resolution_date` is the completion date / termination (or withdrawal) announcement date.
* `target_public=false` rows (private / subsidiary targets) are kept for outcome-label
  completeness but have no target price series.
* Tickers are the tickers at the time of the deal; many are now delisted / reused.
  CIK resolution validates names so a reused ticker cannot silently map to another company.
"""
from __future__ import annotations
import pandas as pd
from . import config
from .io_utils import write_csv, read_csv
from .schemas import columns

V = "curated_public_record_unverified_against_filing"
SRC_C = "Announcement 8-K/press release (Item 1.01); closing 8-K (Item 2.01)"
SRC_T = "Announcement 8-K/press release (Item 1.01); termination 8-K (Item 1.02) / press release"

# (deal_id, acquirer, target, acq_tkr, tgt_tkr, announce, cash_price, ratio, cash_component,
#  consideration, outcome, resolution, target_public, verification, sources, notes)
_N = None
_ROWS = [
    ("MRVL_LITE_2026", "Marvell Technology, Inc.", "Lumentum Holdings Inc.", "MRVL", "LITE",
     "2026-11-02", _N, 4.5, _N, "stock", "active", _N, True, "verified_sec_filing",
     "SEC EDGAR: Marvell 8-K Item 1.01 acc. 0001193125-26-442717 (filed 2026-11-02, agreement dated 2026-11-01); "
     "Lumentum 8-K acc. 0001193125-26-442758",
     "ACTIVE CASE STUDY. Fixed exchange ratio 4.500 MRVL per LITE common share (per 8-K). Two-step merger via "
     "Java Merger Sub I/II. Needs MRVL and LITE stockholder votes, HSR + other approvals. Outside date 2027-11-01, "
     "extendable to 2028-02-01/05-01/08-01. Regulatory termination fee $3.2bn payable to Lumentum in specified cases. "
     "Series A preferred election to Marvell Series B preferred exists. Verify amendments in later phases."),
    ("MSFT_LNKD_2016", "Microsoft Corporation", "LinkedIn Corporation", "MSFT", "LNKD", "2016-06-13", 196.00, _N, _N,
     "cash", "completed", "2016-12-08", True, V, SRC_C, _N),
    ("MSFT_ATVI_2022", "Microsoft Corporation", "Activision Blizzard, Inc.", "MSFT", "ATVI", "2022-01-18", 95.00, _N, _N,
     "cash", "completed", "2023-10-13", True, V, SRC_C, "Extended review by FTC, EC and UK CMA; long time-to-close."),
    ("AVGO_VMW_2022", "Broadcom Inc.", "VMware, Inc.", "AVGO", "VMW", "2022-05-26", _N, _N, _N,
     "mixed", "completed", "2023-11-22", True, V, SRC_C,
     "Mixed cash/stock with holder election and proration; per-share components left null pending filing parse."),
    ("AMZN_WFM_2017", "Amazon.com, Inc.", "Whole Foods Market, Inc.", "AMZN", "WFM", "2017-06-16", 42.00, _N, _N,
     "cash", "completed", "2017-08-28", True, V, SRC_C, _N),
    ("CRM_WORK_2020", "Salesforce, Inc.", "Slack Technologies, Inc.", "CRM", "WORK", "2020-12-01", _N, 0.0776, 26.79,
     "mixed", "completed", "2021-07-21", True, V, SRC_C, "$26.79 cash + 0.0776 CRM shares per Slack share."),
    ("ORCL_N_2016", "Oracle Corporation", "NetSuite Inc.", "ORCL", "N", "2016-07-28", 109.00, _N, _N,
     "cash", "completed", "2016-11-07", True, V, SRC_C, "Ticker 'N' was later reused by another issuer; validate CIK by name."),
    ("PFE_SGEN_2023", "Pfizer Inc.", "Seagen Inc.", "PFE", "SGEN", "2023-03-13", 229.00, _N, _N,
     "cash", "completed", "2023-12-14", True, V, SRC_C, _N),
    ("AMGN_HZNP_2022", "Amgen Inc.", "Horizon Therapeutics plc", "AMGN", "HZNP", "2022-12-12", 116.50, _N, _N,
     "cash", "completed", "2023-10-06", True, V, SRC_C, "FTC challenged; settled by consent order. Irish-domiciled target."),
    ("XOM_PXD_2023", "Exxon Mobil Corporation", "Pioneer Natural Resources Company", "XOM", "PXD", "2023-10-11", _N, 2.3234, _N,
     "stock", "completed", "2024-05-03", True, V, SRC_C, "All-stock, fixed ratio."),
    ("CVX_HES_2023", "Chevron Corporation", "Hess Corporation", "CVX", "HES", "2023-10-23", _N, 1.025, _N,
     "stock", "completed", "2025-07-18", True, V, SRC_C, "All-stock, fixed ratio; delayed by Hess-Exxon/Chevron arbitration over ROFR."),
    ("SNPS_ANSS_2024", "Synopsys, Inc.", "ANSYS, Inc.", "SNPS", "ANSS", "2024-01-16", _N, 0.345, 197.00,
     "mixed", "completed", "2025-07-17", True, V, SRC_C, "$197.00 cash + 0.345 SNPS shares per ANSS share."),
    ("CSCO_SPLK_2023", "Cisco Systems, Inc.", "Splunk Inc.", "CSCO", "SPLK", "2023-09-21", 157.00, _N, _N,
     "cash", "completed", "2024-03-18", True, V, SRC_C, _N),
    ("COF_DFS_2024", "Capital One Financial Corporation", "Discover Financial Services", "COF", "DFS", "2024-02-19", _N, 1.0192, _N,
     "stock", "completed", "2025-05-18", True, V, SRC_C, "All-stock, fixed ratio; bank-regulatory approvals (Fed/OCC) required."),
    ("AMD_XLNX_2020", "Advanced Micro Devices, Inc.", "Xilinx, Inc.", "AMD", "XLNX", "2020-10-27", _N, 1.7234, _N,
     "stock", "completed", "2022-02-14", True, V, SRC_C, "All-stock; lengthy SAMR (China) review."),
    ("MUSK_TWTR_2022", "Elon Musk (X Holdings I, Inc.)", "Twitter, Inc.", _N, "TWTR", "2022-04-25", 54.20, _N, _N,
     "cash", "completed", "2022-10-27", True, V, SRC_C,
     "Buyer is an individual/private vehicle (no acquirer ticker). Buyer sought to terminate in July 2022; "
     "deal closed after litigation."),
    ("MSFT_NUAN_2021", "Microsoft Corporation", "Nuance Communications, Inc.", "MSFT", "NUAN", "2021-04-12", 56.00, _N, _N,
     "cash", "completed", "2022-03-04", True, V, SRC_C, _N),
    ("NIPPON_X_2023", "Nippon Steel Corporation", "United States Steel Corporation", "5401.T", "X", "2023-12-18", 55.00, _N, _N,
     "cash", "completed", "2025-06-18", True, V, SRC_C,
     "Politically contested; CFIUS review and presidential action preceded closing. Ticker 'X' is delisted post-close."),
    ("AVGO_CA_2018", "Broadcom Inc.", "CA, Inc.", "AVGO", "CA", "2018-07-11", 44.50, _N, _N,
     "cash", "completed", "2018-11-05", True, V, SRC_C, "Ticker 'CA' has been reused / is ambiguous; validate CIK by name."),
    ("LITE_OCLR_2018", "Lumentum Holdings Inc.", "Oclaro, Inc.", "LITE", "OCLR", "2018-03-12", _N, 0.0636, 5.60,
     "mixed", "completed", "2018-12-10", True, V, SRC_C,
     "$5.60 cash + 0.0636 LITE shares per Oclaro share. Long SAMR review."),
    ("MRVL_IPHI_2020", "Marvell Technology Group Ltd", "Inphi Corporation", "MRVL", "IPHI", "2020-10-29", _N, _N, _N,
     "mixed", "completed", "2021-04-20", True, V, SRC_C,
     "Cash+stock; per-share components left null pending filing parse. Acquirer CIK changed in the 2021 Delaware "
     "redomestication (old Marvell Technology Group Ltd -> Marvell Technology, Inc.): identity must be date-aware."),
    # ---- terminated / withdrawn ----
    ("KR_ACI_2022", "The Kroger Co.", "Albertsons Companies, Inc.", "KR", "ACI", "2022-10-14", 34.10, _N, _N,
     "cash", "terminated", "2024-12-10", True, V, SRC_T, "FTC challenge; court granted preliminary injunction; Kroger terminated."),
    ("NVDA_ARM_2020", "NVIDIA Corporation", "Arm Limited (from SoftBank)", "NVDA", _N, "2020-09-13", _N, _N, _N,
     "mixed", "terminated", "2022-02-08", False, V, SRC_T,
     "Target was privately held by SoftBank (no ticker, no price series). Cash+stock; no per-share price. "
     "Terminated amid FTC/CMA/EC opposition."),
    ("LMT_AJRD_2020", "Lockheed Martin Corporation", "Aerojet Rocketdyne Holdings, Inc.", "LMT", "AJRD", "2020-12-20", 56.00, _N, _N,
     "cash", "terminated", "2022-02-13", True, V, SRC_T, "FTC sued to block (Jan 2022); Lockheed terminated."),
    ("V_PLAID_2020", "Visa Inc.", "Plaid Inc.", "V", _N, "2020-01-13", _N, _N, _N,
     "cash", "terminated", "2021-01-12", False, V, SRC_T,
     "Private target (no ticker). DOJ antitrust suit; terminated by mutual agreement. Headline price not per-share."),
    ("AON_WLTW_2020", "Aon plc", "Willis Towers Watson plc", "AON", "WLTW", "2020-03-09", _N, 1.08, _N,
     "stock", "terminated", "2021-07-16", True, V, SRC_T, "All-stock; DOJ suit; terminated after failed to resolve US/EC review."),
    ("TPR_CPRI_2023", "Tapestry, Inc.", "Capri Holdings Limited", "TPR", "CPRI", "2023-08-10", 57.00, _N, _N,
     "cash", "terminated", "2024-11-18", True, V, SRC_T, "FTC injunction granted; terminated after."),
    ("JBLU_SAVE_2022", "JetBlue Airways Corporation", "Spirit Airlines, Inc.", "JBLU", "SAVE", "2022-07-28", 33.50, _N, _N,
     "cash", "terminated", "2024-03-04", True, V, SRC_T,
     "Headline $33.50 incl. $2.00 pre-closing cash element per announcement; DOJ suit; court blocked (Jan 2024)."),
    ("ADBE_FIGMA_2022", "Adobe Inc.", "Figma, Inc.", "ADBE", _N, "2022-09-15", _N, _N, _N,
     "mixed", "terminated", "2023-12-18", False, V, SRC_T, "Private target. EC/CMA concerns; mutual termination."),
    ("SPLS_ODP_2015", "Staples, Inc.", "Office Depot, Inc.", "SPLS", "ODP", "2015-02-04", _N, 0.2188, 7.25,
     "mixed", "terminated", "2016-05-10", True, V, SRC_T, "$7.25 cash + 0.2188 Staples shares per Office Depot share; FTC suit; court blocked."),
    ("CMCSA_TWC_2014", "Comcast Corporation", "Time Warner Cable Inc.", "CMCSA", "TWC", "2014-02-13", _N, 2.875, _N,
     "stock", "terminated", "2015-04-24", True, V, SRC_T, "All-stock, fixed ratio; abandoned under DOJ/FCC scrutiny."),
    ("T_TMUS_2011", "AT&T Inc.", "T-Mobile USA (from Deutsche Telekom)", "T", _N, "2011-03-20", _N, _N, _N,
     "cash", "terminated", "2011-12-19", False, V, SRC_T, "Target was a Deutsche Telekom subsidiary; DOJ suit; FCC opposition."),
    ("QCOM_NXPI_2016", "Qualcomm Incorporated", "NXP Semiconductors N.V.", "QCOM", "NXPI", "2016-10-27", 110.00, _N, _N,
     "cash", "terminated", "2018-07-26", True, V, SRC_T, "Lapsed awaiting China SAMR approval during US-China trade dispute."),
    ("AVGO_QCOM_2017", "Broadcom Limited", "Qualcomm Incorporated", "AVGO", "QCOM", "2017-11-06", 70.00, _N, _N,
     "mixed", "withdrawn", "2018-03-14", True, V,
     "Public unsolicited proposal (press release / SC 14A materials); withdrawal press release",
     "HOSTILE/unsolicited, never an executed merger agreement. Headline $70 = $60 cash + $10 Broadcom stock. "
     "Blocked by presidential order (CFIUS). Withdrawal date: MEDIUM confidence, verify against filings."),
    ("PFE_AGN_2015", "Pfizer Inc.", "Allergan plc", "PFE", "AGN", "2015-11-23", _N, 11.3, _N,
     "stock", "terminated", "2016-04-06", True, V, SRC_T, "Tax-inversion deal terminated after US Treasury rule changes."),
    ("HAL_BHI_2014", "Halliburton Company", "Baker Hughes Incorporated", "HAL", "BHI", "2014-11-17", _N, 0.757, 19.00,
     "mixed", "terminated", "2016-05-01", True, V, SRC_T, "$19.00 cash + 0.757 HAL shares per BHI share; DOJ suit; terminated."),
    ("INTC_TSEM_2022", "Intel Corporation", "Tower Semiconductor Ltd.", "INTC", "TSEM", "2022-02-15", 53.00, _N, _N,
     "cash", "terminated", "2023-08-16", True, V, SRC_T, "Israeli target; terminated after failing to obtain China SAMR approval in time."),
]


def build_universe() -> pd.DataFrame:
    cols = columns("deal_universe")
    rows = []
    for r in _ROWS:
        (did, acq, tgt, at, tt, ann, px, ratio, cashc, ctype, outc, res, pub, ver, src, notes) = r
        rows.append(dict(deal_id=did, acquirer_name=acq, target_name=tgt, acquirer_ticker=at,
                         target_ticker=tt, announce_date=ann, offer_price_per_share=px,
                         exchange_ratio=ratio, cash_per_share=cashc, consideration_type=ctype,
                         outcome=outc, resolution_date=res,
                         target_public="true" if pub else "false", currency="USD",
                         verification_status=ver, sources=src, notes=notes))
    df = pd.DataFrame(rows)[cols].sort_values(["announce_date", "deal_id"]).reset_index(drop=True)
    return df


def write_universe(path=None):
    path = path or config.UNIVERSE_CSV
    return write_csv(build_universe(), path, "deal_universe")


def load_universe(path=None) -> pd.DataFrame:
    return read_csv(path or config.UNIVERSE_CSV, "deal_universe")
