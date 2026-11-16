"""SRT pricer tab (brique 8, main tab). Placeholder of 8a: content in 8c."""

from lib import components

components.page_head("SRT pricer", "Price a first-loss tranche of a synthetic risk transfer on a bank's loan pool.")
if components.require_data():
    components.coming_soon("8c", [
        "Inputs: FDIC bank or manual entry, pool size, loan mix, states, attachment / detachment, maturity, "
        "required yield, proposed coupon",
        "Advanced options: LGD, correlation, Basel rho (comparison), Gaussian / Student copula, persistence, "
        "half-life, pool quality, amortisation, number of loans",
        "Outputs: fair vs proposed coupon, GO / NO GO, margin, expected loss, VaR and ES, wipe-out probability, IRR",
        "Charts: loss distributions, IRR, losses by year and loan type, cash flows, sensitivities, "
        "crisis replays (S&L, GFC, Covid)",
        "Side-by-side deal comparison and export",
    ])
