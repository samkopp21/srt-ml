"""English presentation labels for the unchanged 52-variable model catalogue."""

from __future__ import annotations


# label, definition, unit. The source definitions remain in config/features.yaml.
LABELS = {
    "log_assets_2026": ("Log real assets", "Natural log of total assets in 2026 US dollars; FDIC assets are converted from $000 and adjusted with CPI.", "log USD (2026)"),
    "size_rank": ("Asset size rank", "Rank by total assets within the call-report quarter; 1 is the largest bank.", "rank"),
    "top100": ("Top 100 bank", "One if the bank's asset size rank is 100 or less; zero otherwise.", "0 / 1"),
    "share_re": ("Real estate share", "Real estate loans divided by the sum of the four loan-family balances, times 100.", "% of family balances"),
    "share_ci": ("C&I share", "Commercial and industrial loans divided by the sum of the four loan-family balances, times 100.", "% of family balances"),
    "share_con": ("Consumer share", "Consumer loans divided by the sum of the four loan-family balances, times 100.", "% of family balances"),
    "share_other": ("Other loan share", "Other loans, floored at zero, divided by the sum of the four loan-family balances, times 100.", "% of family balances"),
    "share_re_res": ("Residential real estate share", "Loans secured by 1–4 family residential property divided by the sum of four loan-family balances, times 100. Missing before 1991.", "% of family balances"),
    "share_re_cre": ("Commercial real estate share", "Nonresidential commercial real estate loans divided by the sum of four loan-family balances, times 100. Missing before 1991.", "% of family balances"),
    "share_re_cons": ("Construction loan share", "Construction and land loans divided by the sum of four loan-family balances, times 100. Missing before 1991.", "% of family balances"),
    "loan_growth_yoy": ("Loan growth, 1 year", "100 × (gross loans at t / gross loans at t−4 − 1). Missing if the earlier quarter is absent or a merger occurs during t−3…t.", "% change"),
    "asset_growth_yoy": ("Asset growth, 1 year", "100 × (assets at t / assets at t−4 − 1). Missing if the earlier quarter is absent or a merger occurs during t−3…t.", "% change"),
    "loan_growth_3y": ("Loan growth, 3 years", "100 × (gross loans at t / gross loans at t−12 − 1). Missing if the earlier quarter is absent or a merger occurs during t−11…t.", "% change"),
    "lev_ratio": ("Tier 1 leverage ratio", "Tier 1 leverage capital ratio; the main capital measure. Zero is treated as missing.", "%"),
    "eq_assets": ("Equity / assets", "Equity as a percentage of total assets (FDIC EQV). Zero is treated as missing.", "%"),
    "tier1_rwa": ("Tier 1 / risk-weighted assets", "Tier 1 capital divided by risk-weighted assets, times 100. Zero is treated as missing.", "%"),
    "total_rwa": ("Total capital / risk-weighted assets", "Total regulatory capital divided by risk-weighted assets, times 100. Zero is treated as missing.", "%"),
    "cblr_flag": ("Community-bank leverage flag", "Since 2020, one when the leverage ratio is available and the Tier 1 risk-weighted capital ratio is missing; a proxy for CBLR reporting.", "0 / 1"),
    "npl_ratio": ("Nonperforming loan ratio", "Loans 90+ days past due and nonaccrual loans divided by gross loans, times 100.", "% of gross loans"),
    "nonaccrual_ratio": ("Nonaccrual loan ratio", "Nonaccrual loans divided by gross loans, times 100.", "% of gross loans"),
    "pd90_ratio": ("90+ day past-due loan ratio", "Loans 90+ days past due that still accrue interest divided by gross loans, times 100.", "% of gross loans"),
    "allowance_ratio": ("Loan-loss allowance ratio", "Loan-loss allowances divided by gross loans, times 100.", "% of gross loans"),
    "provision_rate": ("Provision rate, quarter", "Quarterly provision expense × 4 / current gross loans × 100.", "% annualised"),
    "provision_rate_4q": ("Provision rate, trailing year", "Sum of provisions in t−3…t divided by mean gross loans over t−4…t, times 100. Requires consecutive quarters.", "% over 4 quarters"),
    "npl_change_yoy": ("NPL ratio change, 1 year", "Nonperforming loan ratio at t minus its value at t−4. Missing if t−4 is absent.", "percentage points"),
    "roa": ("Return on assets, quarter", "Quarterly net income × 4 / current total assets × 100.", "% annualised"),
    "roa_4q": ("Return on assets, trailing year", "Sum of net income in t−3…t divided by mean assets over t−4…t, times 100. Requires consecutive quarters.", "% over 4 quarters"),
    "dep_assets": ("Deposits / assets", "Deposits divided by total assets, times 100.", "%"),
    "nco_rate_q": ("Net charge-off rate, quarter", "Net charge-offs in quarter t × 4 / gross loans at t × 100.", "% annualised"),
    "nco_rate_4q": ("Net charge-off rate, trailing year", "Sum of net charge-offs in t−3…t divided by mean gross loans over t−4…t, times 100. Requires consecutive quarters.", "% over 4 quarters"),
    "nco_re_rate_4q": ("Real estate loss rate, trailing year", "Sum of real estate net charge-offs in t−3…t divided by mean real estate loans over t−4…t, times 100. Requires consecutive quarters.", "% over 4 quarters"),
    "nco_ci_rate_4q": ("C&I loss rate, trailing year", "Sum of C&I net charge-offs in t−3…t divided by mean C&I loans over t−4…t, times 100. Requires consecutive quarters.", "% over 4 quarters"),
    "nco_con_rate_4q": ("Consumer loss rate, trailing year", "Sum of consumer net charge-offs in t−3…t divided by mean consumer loans over t−4…t, times 100. Requires consecutive quarters.", "% over 4 quarters"),
    "quarter": ("Calendar quarter", "Quarter of the call-report date, from 1 to 4; captures provision and income seasonality.", "quarter number"),
    "thrift": ("Savings institution", "One for FDIC bank classes SB, SI or SL; zero otherwise.", "0 / 1"),
    "region": ("Headquarters Census division", "US Census division of the headquarters state; nine divisions, with territories assigned to Other.", "category"),
    "STALP": ("Headquarters state", "FDIC state code for the bank's headquarters; loan locations may differ.", "category"),
    "ur_level": ("State unemployment rate", "State unemployment rate in the final month of the quarter, usually published about three weeks later.", "%"),
    "ur_change_yoy": ("State unemployment change", "State unemployment rate minus its value in the same month one year earlier.", "percentage points"),
    "hpi_growth_yoy": ("State house-price growth", "Year-on-year growth of the state's FHFA house-price index from quarter t−5 to t−1.", "% change"),
    "fedfunds": ("Fed funds rate", "Average federal funds rate over the three months of the quarter.", "%"),
    "term_spread": ("Treasury term spread", "Quarterly mean 10-year Treasury yield minus quarterly mean 2-year Treasury yield.", "percentage points"),
    "baa_spread": ("Baa credit spread", "Quarterly mean daily Baa corporate yield spread over the 10-year Treasury yield.", "percentage points"),
    "mortgage30": ("30-year mortgage rate", "Quarterly mean of the weekly 30-year mortgage rate.", "%"),
    "oil_growth_yoy": ("WTI oil-price growth", "Year-on-year growth of the quarterly average WTI oil price, t versus t−4.", "% change"),
    "unrate_nat": ("US unemployment rate", "National unemployment rate in the final month of the quarter.", "%"),
    "sahm": ("Sahm indicator", "Three-month mean US unemployment rate minus the lowest such mean over the preceding 12 months, at the final month of the quarter.", "percentage points"),
    "sahm_flag": ("Sahm recession flag", "One when the Sahm indicator is at least 0.5 percentage point; zero otherwise.", "0 / 1"),
    "gdp_growth_yoy": ("Real GDP growth", "Year-on-year real GDP growth from quarter t−5 to t−1.", "% change"),
    "nat_nco_small": ("Fed smaller-bank loss rate", "National net charge-off rate for banks outside the top 100, in quarter t−1.", "% annualised"),
    "nat_nco_top100": ("Fed top-100 loss rate", "National net charge-off rate for the 100 largest banks, in quarter t−1.", "% annualised"),
    "nat_delinq": ("Fed commercial-bank delinquency rate", "National loan delinquency rate for all commercial banks, in quarter t−1.", "%"),
}

GROUPS = {
    "taille": "Bank size", "composition": "Loan composition", "croissance": "Balance-sheet growth",
    "capital": "Capital", "qualite": "Credit quality", "rentabilite": "Profitability and funding",
    "pertes_passees": "Past losses", "calendrier": "Calendar", "indicateurs": "Bank indicators",
    "macro_etat": "State macroeconomy", "macro_nationale": "National macroeconomy",
}


def label(feature: str) -> str:
    return LABELS[feature][0]


def publication_lag(feature: str, group: str) -> str:
    if group == "macro_etat":
        return "About 8 weeks; one-quarter model lag" if feature == "hpi_growth_yoy" else "About 3 weeks after month-end"
    if feature.startswith("nat_"):
        return "One-quarter model lag; exact historical release dates not verified"
    if feature == "gdp_growth_yoy":
        return "One-quarter model lag; revisions are not vintage-adjusted"
    if group == "macro_nationale":
        return "Available by decision date in the protocol; no vintage archive"
    if group == "calendrier":
        return "Known at quarter-end"
    return "Call reports: about 30–45 days after quarter-end"
