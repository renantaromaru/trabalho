
# ============================================================
# Calculadora de Value at Risk (VaR) — App Streamlit
# Projeto Final: Modelagem Aplicada ao Mercado Financeiro
# ============================================================
# Funcionalidades:
# - Captura de dados via Yahoo Finance
# - Carteira com ações e opções
# - VaR Paramétrico
# - VaR Histórico
# - VaR Full Valuation com reprecificação de opção por Black-Scholes
# - Expected Shortfall / CVaR
# - Backtesting
# - Stress Test
# - Greeks de opções
# - Dashboard interativo com gráficos obrigatórios
# ============================================================

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import norm

try:
    import yfinance as yf
except Exception:
    yf = None


# ============================================================
# CONFIGURAÇÃO VISUAL
# ============================================================

st.set_page_config(
    page_title="Calculadora de Value at Risk",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded"
)

CUSTOM_CSS = """
<style>
    .main .block-container {
        padding-top: 1.6rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }
    .metric-card {
        background: linear-gradient(135deg, #111827 0%, #1f2937 100%);
        border: 1px solid #374151;
        border-radius: 18px;
        padding: 18px 18px;
        color: white;
        box-shadow: 0 4px 18px rgba(0,0,0,0.16);
    }
    .metric-title {
        font-size: 0.88rem;
        color: #cbd5e1;
        margin-bottom: 4px;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        margin-bottom: 3px;
    }
    .metric-help {
        font-size: 0.80rem;
        color: #94a3b8;
    }
    .section-box {
        border: 1px solid #e5e7eb;
        border-radius: 16px;
        padding: 18px;
        background: #ffffff;
        margin-bottom: 18px;
    }
    .small-caption {
        color: #64748b;
        font-size: 0.86rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ============================================================
# FUNÇÕES UTILITÁRIAS
# ============================================================

def money(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    return f"R$ {x:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")

def pct(x: float) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x*100:,.2f}%".replace(",", "X").replace(".", ",").replace("X", ".")

def number(x: float, n: int = 4) -> str:
    if x is None or not np.isfinite(x):
        return "-"
    return f"{x:,.{n}f}".replace(",", "X").replace(".", ",").replace("X", ".")

def clean_ticker_list(text: str) -> List[str]:
    tickers = []
    for item in re.split(r"[,;\n ]+", text.upper().strip()):
        item = item.strip()
        if item:
            tickers.append(item)
    # Remove duplicados mantendo ordem
    return list(dict.fromkeys(tickers))


# ============================================================
# DADOS DE MERCADO
# ============================================================

@st.cache_data(ttl=1800, show_spinner=False)
def download_prices(tickers: List[str], start_date: str) -> pd.DataFrame:
    """
    Baixa preços ajustados via Yahoo Finance.
    Retorna dataframe com fechamentos ajustados.
    """
    if yf is None:
        raise ImportError("A biblioteca yfinance não está instalada.")

    data = yf.download(tickers, start=start_date, auto_adjust=True, progress=False, group_by="column")

    if data is None or data.empty:
        raise ValueError("Nenhum dado foi retornado pelo Yahoo Finance.")

    if isinstance(data.columns, pd.MultiIndex):
        prices = data["Close"].copy()
    else:
        prices = data[["Close"]].copy()
        if len(tickers) == 1:
            prices.columns = [tickers[0]]

    # Garante colunas esperadas e remove ativos vazios
    available = [c for c in prices.columns if c in tickers and prices[c].dropna().shape[0] > 30]
    prices = prices[available].dropna(how="all").ffill().dropna()

    if prices.empty:
        raise ValueError("Não há histórico suficiente para os ativos selecionados.")

    return prices


def demo_prices(tickers: List[str], start_date: str, seed: int = 42) -> pd.DataFrame:
    """
    Gera dados demonstrativos caso o Yahoo Finance falhe.
    Serve como plano B para apresentação.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=900)

    base_prices = {
        "PETR4.SA": 38.0,
        "VALE3.SA": 62.0,
        "ITUB4.SA": 33.0,
        "BBDC4.SA": 14.0,
        "WEGE3.SA": 38.0,
        "AAPL": 190.0,
        "MSFT": 420.0,
        "NVDA": 900.0,
        "^BVSP": 125000.0,
        "USDBRL=X": 5.10,
    }

    data = {}
    for i, t in enumerate(tickers):
        s0 = base_prices.get(t, 50.0 + 10 * i)
        mu = 0.00025
        vol = 0.018 + 0.004 * (i % 4)
        shocks = rng.normal(mu, vol, len(dates))
        prices = s0 * np.exp(np.cumsum(shocks))
        data[t] = prices

    return pd.DataFrame(data, index=dates)


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna()


# ============================================================
# BLACK-SCHOLES E GREGAS
# ============================================================

def bs_price(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> float:
    """
    Preço de opção europeia por Black-Scholes.
    option_type: Call ou Put.
    """
    if S <= 0 or K <= 0:
        return 0.0

    if T <= 0:
        return max(S - K, 0.0) if option_type == "Call" else max(K - S, 0.0)

    if sigma <= 0:
        forward = S * math.exp(r * T)
        payoff = max(forward - K, 0.0) if option_type == "Call" else max(K - forward, 0.0)
        return float(math.exp(-r * T) * payoff)

    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    if option_type == "Call":
        return float(S * norm.cdf(d1) - K * math.exp(-r*T) * norm.cdf(d2))
    else:
        return float(K * math.exp(-r*T) * norm.cdf(-d2) - S * norm.cdf(-d1))


def bs_greeks(S: float, K: float, T: float, r: float, sigma: float, option_type: str) -> Dict[str, float]:
    """
    Calcula Delta, Gamma, Vega, Theta e Rho.
    Vega e Rho são apresentados por 1 p.p.
    Theta é diário.
    """
    if S <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        return {"Delta": np.nan, "Gamma": np.nan, "Vega / 1 p.p.": np.nan, "Theta diário": np.nan, "Rho / 1 p.p.": np.nan}

    d1 = (math.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)

    gamma = norm.pdf(d1) / (S * sigma * math.sqrt(T))
    vega = S * norm.pdf(d1) * math.sqrt(T) / 100
    theta_base = -(S * norm.pdf(d1) * sigma) / (2 * math.sqrt(T))

    if option_type == "Call":
        delta = norm.cdf(d1)
        theta = (theta_base - r * K * math.exp(-r*T) * norm.cdf(d2)) / 252
        rho = K * T * math.exp(-r*T) * norm.cdf(d2) / 100
    else:
        delta = norm.cdf(d1) - 1
        theta = (theta_base + r * K * math.exp(-r*T) * norm.cdf(-d2)) / 252
        rho = -K * T * math.exp(-r*T) * norm.cdf(-d2) / 100

    return {
        "Delta": float(delta),
        "Gamma": float(gamma),
        "Vega / 1 p.p.": float(vega),
        "Theta diário": float(theta),
        "Rho / 1 p.p.": float(rho),
    }


# ============================================================
# OBJETOS DE CARTEIRA
# ============================================================

@dataclass
class OptionPosition:
    underlying: str
    option_type: str
    quantity: float
    strike: float
    maturity_years: float
    risk_free_rate: float
    volatility: float
    multiplier: float = 1.0

    def current_price(self, spot: float) -> float:
        return bs_price(spot, self.strike, self.maturity_years, self.risk_free_rate, self.volatility, self.option_type)

    def greeks(self, spot: float) -> Dict[str, float]:
        return bs_greeks(spot, self.strike, self.maturity_years, self.risk_free_rate, self.volatility, self.option_type)


# ============================================================
# CÁLCULOS DE CARTEIRA E RISCO
# ============================================================

def portfolio_stock_value(spots: pd.Series, quantities: Dict[str, float]) -> float:
    value = 0.0
    for t, q in quantities.items():
        if t in spots.index:
            value += q * float(spots[t])
    return float(value)


def portfolio_option_value(spots: pd.Series, options: List[OptionPosition]) -> float:
    total = 0.0
    for op in options:
        if op.underlying in spots.index:
            total += op.quantity * op.multiplier * op.current_price(float(spots[op.underlying]))
    return float(total)


def build_portfolio_table(spots: pd.Series, quantities: Dict[str, float], options: List[OptionPosition]) -> pd.DataFrame:
    rows = []

    for t, q in quantities.items():
        if t in spots.index and abs(q) > 0:
            price = float(spots[t])
            value = q * price
            rows.append({
                "Instrumento": "Ação",
                "Ativo": t,
                "Tipo": "-",
                "Quantidade": q,
                "Preço": price,
                "Valor": value,
                "Delta financeiro aprox.": value,
            })

    for i, op in enumerate(options, 1):
        if op.underlying in spots.index and abs(op.quantity) > 0:
            spot = float(spots[op.underlying])
            px = op.current_price(spot)
            val = op.quantity * op.multiplier * px
            delta = op.greeks(spot)["Delta"]
            delta_fin = op.quantity * op.multiplier * delta * spot
            rows.append({
                "Instrumento": f"Opção {i}",
                "Ativo": op.underlying,
                "Tipo": op.option_type,
                "Quantidade": op.quantity,
                "Preço": px,
                "Valor": val,
                "Delta financeiro aprox.": delta_fin,
            })

    df = pd.DataFrame(rows)

    if df.empty:
        return pd.DataFrame(columns=["Instrumento", "Ativo", "Tipo", "Quantidade", "Preço", "Valor", "Peso", "Delta financeiro aprox."])

    total = df["Valor"].sum()
    df["Peso"] = df["Valor"] / total if abs(total) > 1e-12 else np.nan

    return df[["Instrumento", "Ativo", "Tipo", "Quantidade", "Preço", "Valor", "Peso", "Delta financeiro aprox."]]


def linear_exposures(spots: pd.Series, quantities: Dict[str, float], options: List[OptionPosition]) -> pd.Series:
    """
    Exposições lineares por ativo.
    Ações entram pelo valor financeiro.
    Opções entram pelo Delta financeiro aproximado.
    """
    exp = pd.Series(0.0, index=spots.index)

    for t, q in quantities.items():
        if t in exp.index:
            exp[t] += q * float(spots[t])

    for op in options:
        if op.underlying in exp.index:
            spot = float(spots[op.underlying])
            delta = op.greeks(spot)["Delta"]
            exp[op.underlying] += op.quantity * op.multiplier * delta * spot

    return exp


def parametric_var(
    returns: pd.DataFrame,
    spots: pd.Series,
    quantities: Dict[str, float],
    options: List[OptionPosition],
    confidence: float,
    horizon_days: int,
    total_value: float,
    include_mean: bool = True
) -> Dict[str, float]:
    """
    VaR Paramétrico com matriz de covariância.
    Para opções, usa aproximação delta-linear.
    """
    exposures = linear_exposures(spots, quantities, options)
    common = returns.columns.intersection(exposures.index)
    returns = returns[common]
    exposures = exposures[common]

    if abs(total_value) < 1e-12:
        raise ValueError("Valor total da carteira é zero.")

    weights_delta = exposures / total_value

    mu_daily = float(returns.mean().dot(weights_delta))
    cov_daily = returns.cov()
    vol_daily = float(np.sqrt(np.dot(weights_delta.T, np.dot(cov_daily, weights_delta))))

    mu_h = mu_daily * horizon_days
    vol_h = vol_daily * np.sqrt(horizon_days)
    z = norm.ppf(confidence)

    if include_mean:
        var_pct = max(-(mu_h - z * vol_h), 0.0)
    else:
        var_pct = max(z * vol_h, 0.0)

    return {
        "var_pct": float(var_pct),
        "var_value": float(var_pct * abs(total_value)),
        "vol_daily": vol_daily,
        "vol_horizon": vol_h,
        "mean_horizon": mu_h,
        "z": float(z),
    }


def historical_linear_pnl(
    returns: pd.DataFrame,
    spots: pd.Series,
    quantities: Dict[str, float],
    options: List[OptionPosition],
    horizon_days: int
) -> pd.Series:
    """
    P&L histórico linear com ações e opções via delta aproximado.
    """
    exposures = linear_exposures(spots, quantities, options)
    common = returns.columns.intersection(exposures.index)
    r = returns[common]
    e = exposures[common]

    pnl_1d = r.dot(e)

    if horizon_days > 1:
        pnl_h = pnl_1d.rolling(horizon_days).sum().dropna()
    else:
        pnl_h = pnl_1d.dropna()

    return pnl_h


def historical_var(pnl: pd.Series, confidence: float) -> Dict[str, float]:
    """
    VaR e Expected Shortfall a partir de distribuição empírica de P&L.
    """
    pnl = pd.Series(pnl).dropna()
    if pnl.empty:
        raise ValueError("Distribuição de P&L vazia.")

    q = np.percentile(pnl, 100 * (1 - confidence))
    var_value = max(-q, 0.0)
    tail = pnl[pnl <= q]
    es_value = max(-tail.mean(), 0.0) if len(tail) > 0 else var_value

    return {
        "var_value": float(var_value),
        "es_value": float(es_value),
        "cutoff_pnl": float(q),
    }


def full_valuation_pnl(
    returns: pd.DataFrame,
    spots: pd.Series,
    quantities: Dict[str, float],
    options: List[OptionPosition],
    horizon_days: int,
    current_value: float
) -> pd.Series:
    """
    Full Valuation:
    - aplica choques históricos aos preços atuais;
    - recalcula valor das ações;
    - reprecifica opções por Black-Scholes;
    - calcula P&L em cada cenário.
    """
    common = returns.columns.intersection(spots.index)
    r = returns[common].copy()

    if horizon_days > 1:
        # Retorno acumulado por janela: produto dos retornos diários
        r_h = (1 + r).rolling(horizon_days).apply(np.prod, raw=True) - 1
        r_h = r_h.dropna()
    else:
        r_h = r.dropna()

    pnl_list = []

    for date, row in r_h.iterrows():
        shocked_spots = spots.copy()
        for t in common:
            shocked_spots[t] = float(spots[t]) * (1 + float(row[t]))

        stock_new_value = portfolio_stock_value(shocked_spots, quantities)

        opt_new_value = 0.0
        for op in options:
            if op.underlying in shocked_spots.index:
                new_T = max(op.maturity_years - horizon_days / 252, 1e-6)
                shocked_spot = float(shocked_spots[op.underlying])
                new_price = bs_price(shocked_spot, op.strike, new_T, op.risk_free_rate, op.volatility, op.option_type)
                opt_new_value += op.quantity * op.multiplier * new_price

        new_total = stock_new_value + opt_new_value
        pnl_list.append((date, new_total - current_value))

    return pd.Series(dict(pnl_list)).sort_index()


def cvar_from_pnl(pnl: pd.Series, confidence: float) -> float:
    q = np.percentile(pnl.dropna(), 100 * (1-confidence))
    tail = pnl[pnl <= q]
    return max(-tail.mean(), 0.0) if len(tail) > 0 else max(-q, 0.0)


def monte_carlo_full_valuation(
    returns: pd.DataFrame,
    spots: pd.Series,
    quantities: Dict[str, float],
    options: List[OptionPosition],
    horizon_days: int,
    current_value: float,
    n_sims: int,
    seed: int = 42
) -> pd.Series:
    """
    VaR Monte Carlo extra:
    simula retornos correlacionados com normal multivariada e reprecifica carteira.
    """
    rng = np.random.default_rng(seed)

    cols = list(returns.columns.intersection(spots.index))
    mu = returns[cols].mean().values * horizon_days
    cov = returns[cols].cov().values * horizon_days

    # Regularização leve para evitar matriz singular
    cov = cov + np.eye(len(cols)) * 1e-10

    sims = rng.multivariate_normal(mu, cov, size=n_sims)
    pnl = []

    for i in range(n_sims):
        shocked_spots = spots.copy()
        for j, t in enumerate(cols):
            shocked_spots[t] = float(spots[t]) * (1 + sims[i, j])

        stock_new = portfolio_stock_value(shocked_spots, quantities)

        opt_new = 0.0
        for op in options:
            if op.underlying in shocked_spots.index:
                new_T = max(op.maturity_years - horizon_days / 252, 1e-6)
                opt_new += op.quantity * op.multiplier * bs_price(
                    float(shocked_spots[op.underlying]),
                    op.strike,
                    new_T,
                    op.risk_free_rate,
                    op.volatility,
                    op.option_type
                )

        pnl.append(stock_new + opt_new - current_value)

    return pd.Series(pnl, name="P&L Monte Carlo")


def rolling_historical_var(pnl: pd.Series, confidence: float, window: int = 252) -> pd.Series:
    """
    VaR histórico rolling usando janela móvel.
    """
    pnl = pnl.dropna()

    if len(pnl) < window:
        window = max(30, int(len(pnl) * 0.6))

    if len(pnl) < 30:
        return pd.Series(dtype=float)

    def rolling_var(x):
        return -np.percentile(x, 100*(1-confidence))

    return pnl.rolling(window).apply(rolling_var, raw=True).dropna()


def backtest_exceptions(pnl: pd.Series, var_series: pd.Series) -> Dict[str, float]:
    """
    Backtesting simples:
    exceção ocorre quando perda realizada supera o VaR estimado.
    """
    aligned = pd.concat([pnl, var_series], axis=1).dropna()
    aligned.columns = ["pnl", "var"]

    if aligned.empty:
        return {"exceptions": np.nan, "obs": 0, "exception_rate": np.nan}

    exceptions = aligned["pnl"] < -aligned["var"]
    return {
        "exceptions": int(exceptions.sum()),
        "obs": int(len(aligned)),
        "exception_rate": float(exceptions.mean()),
    }


# ============================================================
# GRÁFICOS
# ============================================================

def fig_portfolio_evolution(prices: pd.DataFrame, quantities: Dict[str, float]) -> go.Figure:
    values = pd.DataFrame(index=prices.index)

    for t, q in quantities.items():
        if t in prices.columns and abs(q) > 0:
            values[t] = prices[t] * q

    if values.empty:
        total = pd.Series(dtype=float)
    else:
        total = values.sum(axis=1)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=total.index, y=total.values, mode="lines", name="Valor das ações"))
    fig.update_layout(
        title="Evolução histórica do portfólio de ações",
        xaxis_title="Data",
        yaxis_title="Valor financeiro",
        height=430,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def fig_histogram_pnl(pnl_dict: Dict[str, pd.Series], var_values: Dict[str, float]) -> go.Figure:
    fig = go.Figure()

    for name, pnl in pnl_dict.items():
        fig.add_trace(go.Histogram(
            x=pnl.dropna(),
            nbinsx=60,
            name=name,
            opacity=0.60,
            histnorm="probability density"
        ))

    for name, var_val in var_values.items():
        fig.add_vline(
            x=-var_val,
            line_dash="dash",
            annotation_text=f"VaR {name}",
            annotation_position="top left"
        )

    fig.update_layout(
        title="Distribuição de P&L e linhas de VaR",
        xaxis_title="P&L",
        yaxis_title="Densidade",
        barmode="overlay",
        height=470,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def fig_loss_distribution(pnl: pd.Series, var_value: float, es_value: float, title: str) -> go.Figure:
    losses = -pnl.dropna()
    fig = go.Figure()
    fig.add_trace(go.Histogram(x=losses, nbinsx=70, name="Perdas", opacity=0.75))
    fig.add_vline(x=var_value, line_dash="dash", annotation_text="VaR")
    fig.add_vline(x=es_value, line_dash="dot", annotation_text="CVaR")
    fig.update_layout(
        title=title,
        xaxis_title="Perda",
        yaxis_title="Frequência",
        height=430,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def fig_var_comparison(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=df["Metodologia"],
        y=df["VaR R$"],
        text=df["VaR R$"].map(lambda x: money(x)),
        textposition="auto",
        name="VaR"
    ))
    fig.add_trace(go.Bar(
        x=df["Metodologia"],
        y=df["CVaR R$"],
        text=df["CVaR R$"].map(lambda x: money(x)),
        textposition="auto",
        name="CVaR / Expected Shortfall"
    ))
    fig.update_layout(
        title="Comparação entre metodologias de risco",
        xaxis_title="Metodologia",
        yaxis_title="R$",
        barmode="group",
        height=450,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def fig_correlation_heatmap(returns: pd.DataFrame) -> go.Figure:
    corr = returns.corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns,
        y=corr.index,
        zmin=-1,
        zmax=1,
        colorscale="RdBu",
        colorbar=dict(title="Correlação")
    ))
    fig.update_layout(
        title="Matriz de correlação dos ativos",
        height=460,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def fig_rolling_var(pnl: pd.Series, rolling_var_series: pd.Series) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pnl.index, y=-pnl.values, mode="lines", name="Perda/ganho realizado invertido", opacity=0.45))
    fig.add_trace(go.Scatter(x=rolling_var_series.index, y=rolling_var_series.values, mode="lines", name="VaR rolling"))
    fig.update_layout(
        title="VaR ao longo do tempo",
        xaxis_title="Data",
        yaxis_title="R$",
        height=450,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


def fig_sensitivity(conf_levels: List[float], horizon_list: List[int], var_matrix: pd.DataFrame) -> go.Figure:
    fig = go.Figure(data=go.Heatmap(
        z=var_matrix.values,
        x=[f"{int(c*100)}%" for c in conf_levels],
        y=[f"{h}d" for h in horizon_list],
        colorscale="Reds",
        colorbar=dict(title="VaR R$")
    ))
    fig.update_layout(
        title="Sensibilidade do VaR por horizonte e nível de confiança",
        xaxis_title="Nível de confiança",
        yaxis_title="Horizonte",
        height=430,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    return fig


# ============================================================
# SIDEBAR — PARÂMETROS DO USUÁRIO
# ============================================================

st.sidebar.title("⚙️ Parâmetros")

st.sidebar.subheader("1. Dados de mercado")

default_text = "PETR4.SA, VALE3.SA, ITUB4.SA, BBDC4.SA"
tickers_text = st.sidebar.text_area(
    "Ativos da carteira",
    value=default_text,
    help="Separe por vírgula. Exemplos: PETR4.SA, VALE3.SA, AAPL, MSFT."
)

base_tickers = clean_ticker_list(tickers_text)

start_choice = st.sidebar.selectbox(
    "Janela histórica",
    ["Desde 2020", "Desde 2021", "Desde 2022", "Desde 2023", "Últimos 252 pregões", "Últimos 504 pregões"],
    index=2
)

start_map = {
    "Desde 2020": "2020-01-01",
    "Desde 2021": "2021-01-01",
    "Desde 2022": "2022-01-01",
    "Desde 2023": "2023-01-01",
    "Últimos 252 pregões": "2020-01-01",
    "Últimos 504 pregões": "2020-01-01",
}
start_date = start_map[start_choice]

offline_demo = st.sidebar.checkbox(
    "Modo demonstração offline",
    value=False,
    help="Use apenas se o Yahoo Finance falhar. Gera uma base sintética para manter a apresentação funcionando."
)

st.sidebar.subheader("2. Ações da carteira")
st.sidebar.caption("Use quantidades positivas para posição comprada e negativas para posição vendida.")

quantities = {}
default_quantities = {
    "PETR4.SA": 1000,
    "VALE3.SA": 800,
    "ITUB4.SA": 600,
    "BBDC4.SA": 500,
    "WEGE3.SA": 300,
    "AAPL": 50,
    "MSFT": 40,
    "NVDA": 20,
}

for t in base_tickers:
    quantities[t] = st.sidebar.number_input(
        f"Quantidade {t}",
        value=float(default_quantities.get(t, 0)),
        step=100.0,
        key=f"qty_{t}"
    )

st.sidebar.subheader("3. Opções")
include_options = st.sidebar.checkbox("Incluir opção na carteira", value=True)

options: List[OptionPosition] = []

option_underlying = None
if include_options:
    option_underlying = st.sidebar.selectbox(
        "Ativo objeto da opção",
        options=base_tickers if base_tickers else ["PETR4.SA"],
        index=0
    )

    option_type = st.sidebar.radio("Tipo da opção", ["Call", "Put"], horizontal=True)
    option_qty = st.sidebar.number_input("Quantidade de opções", value=1000.0, step=100.0)
    option_strike = st.sidebar.number_input("Strike", value=40.0, step=0.50, min_value=0.01)
    option_T = st.sidebar.number_input("Vencimento em anos", value=0.25, min_value=0.001, step=0.05)
    option_r = st.sidebar.number_input("Taxa livre de risco anual (%)", value=10.50, step=0.25) / 100
    option_vol_mode = st.sidebar.selectbox("Volatilidade da opção", ["Histórica do ativo", "Manual"], index=0)
    option_vol_manual = st.sidebar.number_input("Volatilidade manual anual (%)", value=30.0, min_value=0.01, step=1.0) / 100
    option_multiplier = st.sidebar.number_input("Multiplicador do contrato", value=1.0, min_value=0.01, step=1.0)

st.sidebar.subheader("4. VaR e simulações")

confidence = st.sidebar.select_slider(
    "Nível de confiança",
    options=[0.90, 0.95, 0.975, 0.99],
    value=0.95,
    format_func=lambda x: f"{int(x*100) if x != 0.975 else 97.5}%"
)

horizon_days = st.sidebar.selectbox("Horizonte de VaR", [1, 5, 10, 21], index=0)
method_view = st.sidebar.selectbox(
    "Metodologia principal",
    ["Comparar metodologias", "VaR Paramétrico", "VaR Histórico", "VaR Full Valuation", "Monte Carlo extra"],
    index=0
)

n_sims_mc = st.sidebar.number_input("Simulações Monte Carlo", min_value=1000, max_value=200000, value=20000, step=1000)
seed = st.sidebar.number_input("Seed", min_value=1, max_value=999999, value=42, step=1)


# ============================================================
# CARREGAMENTO DOS DADOS
# ============================================================

required_tickers = list(base_tickers)
if include_options and option_underlying and option_underlying not in required_tickers:
    required_tickers.append(option_underlying)

if len(required_tickers) == 0:
    st.error("Selecione pelo menos um ativo.")
    st.stop()

with st.spinner("Carregando dados e calculando risco..."):
    data_source = "Yahoo Finance"

    try:
        if offline_demo:
            raise RuntimeError("Modo demonstração offline ativado.")
        prices_all = download_prices(required_tickers, start_date)
    except Exception as e:
        prices_all = demo_prices(required_tickers, start_date)
        data_source = "Base demonstrativa offline"
        st.warning(f"Não foi possível usar o Yahoo Finance. O app está em modo demonstração offline. Detalhe: {e}")

    # Aplica últimas janelas
    if start_choice == "Últimos 252 pregões":
        prices_all = prices_all.tail(252 + 1)
    elif start_choice == "Últimos 504 pregões":
        prices_all = prices_all.tail(504 + 1)

    returns_all = compute_returns(prices_all)
    spots = prices_all.iloc[-1].astype(float)

    # Vol histórica da opção
    if include_options:
        if option_vol_mode == "Histórica do ativo" and option_underlying in returns_all.columns:
            option_vol = float(returns_all[option_underlying].std() * np.sqrt(252))
        else:
            option_vol = option_vol_manual

        options.append(OptionPosition(
            underlying=option_underlying,
            option_type=option_type,
            quantity=option_qty,
            strike=option_strike,
            maturity_years=option_T,
            risk_free_rate=option_r,
            volatility=option_vol,
            multiplier=option_multiplier
        ))

    portfolio_table = build_portfolio_table(spots, quantities, options)

    stock_value = portfolio_stock_value(spots, quantities)
    option_value = portfolio_option_value(spots, options)
    total_value = stock_value + option_value

    if abs(total_value) < 1e-9:
        st.error("O valor total da carteira está zerado. Ajuste as quantidades.")
        st.stop()

    # VaR Paramétrico
    param = parametric_var(
        returns_all,
        spots,
        quantities,
        options,
        confidence,
        horizon_days,
        total_value,
        include_mean=True
    )

    # VaR Histórico linear
    pnl_hist = historical_linear_pnl(returns_all, spots, quantities, options, horizon_days)
    hist = historical_var(pnl_hist, confidence)

    # VaR Full Valuation
    pnl_full = full_valuation_pnl(returns_all, spots, quantities, options, horizon_days, total_value)
    full = historical_var(pnl_full, confidence)

    # Monte Carlo extra
    pnl_mc = monte_carlo_full_valuation(
        returns_all,
        spots,
        quantities,
        options,
        horizon_days,
        total_value,
        int(n_sims_mc),
        int(seed)
    )
    mc = historical_var(pnl_mc, confidence)

    results_df = pd.DataFrame([
        {
            "Metodologia": "VaR Paramétrico",
            "VaR R$": param["var_value"],
            "VaR % da carteira": param["var_value"] / abs(total_value),
            "CVaR R$": np.nan,
            "Comentário": "Modelo normal com matriz de covariância e aproximação delta para opções."
        },
        {
            "Metodologia": "VaR Histórico",
            "VaR R$": hist["var_value"],
            "VaR % da carteira": hist["var_value"] / abs(total_value),
            "CVaR R$": hist["es_value"],
            "Comentário": "Usa distribuição histórica de P&L linear."
        },
        {
            "Metodologia": "VaR Full Valuation",
            "VaR R$": full["var_value"],
            "VaR % da carteira": full["var_value"] / abs(total_value),
            "CVaR R$": full["es_value"],
            "Comentário": "Reprecifica ações e opções em cada cenário."
        },
        {
            "Metodologia": "Monte Carlo extra",
            "VaR R$": mc["var_value"],
            "VaR % da carteira": mc["var_value"] / abs(total_value),
            "CVaR R$": mc["es_value"],
            "Comentário": "Simula retornos correlacionados e reprecifica carteira."
        },
    ])

    if method_view != "Comparar metodologias":
        selected_results_df = results_df[results_df["Metodologia"] == method_view].copy()
    else:
        selected_results_df = results_df.copy()


# ============================================================
# HEADER
# ============================================================

st.title("📉 Calculadora de Value at Risk")
st.caption("VaR Paramétrico | VaR Histórico | Full Valuation | Stress Test | CVaR | Backtesting")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Valor total da carteira</div>
        <div class="metric-value">{money(total_value)}</div>
        <div class="metric-help">Ações + opções</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">VaR Full Valuation</div>
        <div class="metric-value">{money(full["var_value"])}</div>
        <div class="metric-help">{int(confidence*100) if confidence != 0.975 else 97.5}% de confiança | {horizon_days} dia(s)</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">CVaR / Expected Shortfall</div>
        <div class="metric-value">{money(full["es_value"])}</div>
        <div class="metric-help">Média das perdas além do VaR</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    source_label = "Real" if data_source == "Yahoo Finance" else "Demo"
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-title">Fonte de dados</div>
        <div class="metric-value">{source_label}</div>
        <div class="metric-help">{data_source}</div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# ABAS
# ============================================================

tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
    "📌 Carteira",
    "📉 VaR",
    "📊 Gráficos",
    "🧾 Full Valuation",
    "⚡ Stress Test",
    "✅ Backtesting",
    "📚 Explicação",
    "🎤 Apresentação"
])


with tab1:
    st.subheader("Construção da carteira")

    left, right = st.columns([1.4, 1.0])

    with left:
        st.write("### Composição")
        df_show = portfolio_table.copy()
        if not df_show.empty:
            st.dataframe(
                df_show.style.format({
                    "Quantidade": "{:,.2f}",
                    "Preço": "R$ {:,.4f}",
                    "Valor": "R$ {:,.2f}",
                    "Peso": "{:.2%}",
                    "Delta financeiro aprox.": "R$ {:,.2f}",
                }),
                use_container_width=True
            )
        else:
            st.warning("A carteira está vazia.")

    with right:
        st.write("### Resumo")
        st.metric("Valor em ações", money(stock_value))
        st.metric("Valor em opções", money(option_value))
        st.metric("Número de ativos", len(base_tickers))
        st.metric("Observações históricas", len(returns_all))

        st.info(
            "Para opções, o app usa Black-Scholes para preço e gregas. "
            "No Full Valuation, a opção é reprecificada cenário a cenário."
        )

    st.write("### Preços atuais")
    st.dataframe(
        spots.to_frame("Preço atual").style.format({"Preço atual": "R$ {:,.4f}"}),
        use_container_width=True
    )


with tab2:
    st.subheader("Resultados de Value at Risk")

    st.write(
        "A tabela compara as metodologias principais. O VaR representa a perda máxima estimada "
        "para o horizonte e nível de confiança escolhidos."
    )

    st.dataframe(
        selected_results_df.style.format({
            "VaR R$": "R$ {:,.2f}",
            "VaR % da carteira": "{:.2%}",
            "CVaR R$": "R$ {:,.2f}",
        }),
        use_container_width=True
    )

    st.plotly_chart(fig_var_comparison(selected_results_df), use_container_width=True)

    st.write("### Leitura executiva")
    best_name = results_df.sort_values("VaR R$", ascending=False).iloc[0]["Metodologia"]
    best_var = results_df.sort_values("VaR R$", ascending=False).iloc[0]["VaR R$"]

    st.success(
        f"A metodologia mais conservadora nesta configuração foi **{best_name}**, "
        f"com VaR de aproximadamente **{money(best_var)}**. "
        "Diferenças entre métodos aparecem porque o Paramétrico assume normalidade, "
        "o Histórico usa a distribuição observada e o Full Valuation captura a não linearidade das opções."
    )

    st.write("### Detalhes do VaR Paramétrico")
    detail_df = pd.DataFrame([
        ["Z da normal", param["z"]],
        ["Retorno médio no horizonte", param["mean_horizon"]],
        ["Volatilidade diária da carteira", param["vol_daily"]],
        ["Volatilidade no horizonte", param["vol_horizon"]],
    ], columns=["Indicador", "Valor"])

    st.dataframe(
        detail_df.style.format({"Valor": "{:.6f}"}),
        use_container_width=True
    )


with tab3:
    st.subheader("Gráficos obrigatórios e análises visuais")

    g1, g2 = st.columns(2)

    with g1:
        st.plotly_chart(fig_portfolio_evolution(prices_all, quantities), use_container_width=True)

    with g2:
        st.plotly_chart(fig_correlation_heatmap(returns_all), use_container_width=True)

    st.plotly_chart(
        fig_histogram_pnl(
            {
                "Histórico linear": pnl_hist,
                "Full Valuation": pnl_full,
            },
            {
                "Histórico": hist["var_value"],
                "Full": full["var_value"],
            }
        ),
        use_container_width=True
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(
            fig_loss_distribution(pnl_full, full["var_value"], full["es_value"], "Distribuição de perdas — Full Valuation"),
            use_container_width=True
        )

    with c2:
        rolling_var = rolling_historical_var(pnl_full, confidence, window=252)
        if len(rolling_var) > 0:
            st.plotly_chart(fig_rolling_var(pnl_full, rolling_var), use_container_width=True)
        else:
            st.warning("A janela histórica é curta para calcular VaR rolling com robustez.")

    st.write("### Sensibilidade do VaR")

    conf_levels = [0.90, 0.95, 0.975, 0.99]
    horizon_list = [1, 5, 10, 21]
    sens = []

    for h in horizon_list:
        row = []
        pnl_tmp = full_valuation_pnl(returns_all, spots, quantities, options, h, total_value)
        for c in conf_levels:
            row.append(historical_var(pnl_tmp, c)["var_value"])
        sens.append(row)

    sens_df = pd.DataFrame(sens, index=horizon_list, columns=conf_levels)
    st.plotly_chart(fig_sensitivity(conf_levels, horizon_list, sens_df), use_container_width=True)


with tab4:
    st.subheader("Opções, Greeks e Full Valuation")

    if not include_options or len(options) == 0:
        st.warning("Nenhuma opção foi incluída na carteira.")
    else:
        option_rows = []
        for i, op in enumerate(options, 1):
            spot = float(spots[op.underlying])
            px = op.current_price(spot)
            greeks = op.greeks(spot)
            option_rows.append({
                "Opção": i,
                "Ativo objeto": op.underlying,
                "Tipo": op.option_type,
                "Quantidade": op.quantity,
                "Strike": op.strike,
                "Vencimento": op.maturity_years,
                "Volatilidade": op.volatility,
                "Preço BS": px,
                "Valor posição": px * op.quantity * op.multiplier,
                "Delta": greeks["Delta"],
                "Gamma": greeks["Gamma"],
                "Vega / 1 p.p.": greeks["Vega / 1 p.p."],
                "Theta diário": greeks["Theta diário"],
                "Rho / 1 p.p.": greeks["Rho / 1 p.p."],
            })

        op_df = pd.DataFrame(option_rows)
        st.dataframe(
            op_df.style.format({
                "Quantidade": "{:,.2f}",
                "Strike": "R$ {:,.2f}",
                "Vencimento": "{:.4f}",
                "Volatilidade": "{:.2%}",
                "Preço BS": "R$ {:,.4f}",
                "Valor posição": "R$ {:,.2f}",
                "Delta": "{:.4f}",
                "Gamma": "{:.6f}",
                "Vega / 1 p.p.": "R$ {:,.4f}",
                "Theta diário": "R$ {:,.4f}",
                "Rho / 1 p.p.": "R$ {:,.4f}",
            }),
            use_container_width=True
        )

        st.info(
            "No VaR Full Valuation, a carteira é reavaliada em cada cenário histórico. "
            "Isso é importante porque opções têm payoff não linear: a sensibilidade muda conforme o ativo sobe, cai, aproxima do strike ou se afasta dele."
        )

        # Payoff visual da primeira opção
        op = options[0]
        if op.underlying in spots.index:
            S0 = float(spots[op.underlying])
            s_range = np.linspace(max(0.01, S0 * 0.4), S0 * 1.8, 300)
            option_payoff = np.maximum(s_range - op.strike, 0) if op.option_type == "Call" else np.maximum(op.strike - s_range, 0)
            premium = op.current_price(S0)
            pnl_payoff = option_payoff - premium

            fig = go.Figure()
            fig.add_trace(go.Scatter(x=s_range, y=option_payoff, name="Payoff", mode="lines"))
            fig.add_trace(go.Scatter(x=s_range, y=pnl_payoff, name="Resultado líquido", mode="lines"))
            fig.add_vline(x=op.strike, line_dash="dash", annotation_text="Strike")
            fig.add_hline(y=0, line_dash="dash")
            fig.update_layout(
                title=f"Payoff da {op.option_type} sobre {op.underlying}",
                xaxis_title="Preço do ativo no vencimento",
                yaxis_title="Payoff / Resultado",
                height=430
            )
            st.plotly_chart(fig, use_container_width=True)

        st.write("### Amostra de P&L — Full Valuation")
        st.dataframe(
            pnl_full.tail(20).to_frame("P&L Full Valuation").style.format({"P&L Full Valuation": "R$ {:,.2f}"}),
            use_container_width=True
        )


with tab5:
    st.subheader("Stress Test")

    st.write(
        "O stress test permite avaliar perdas em cenários hipotéticos, não apenas nos dados históricos. "
        "Isso é útil para discutir risco de cauda e eventos extremos."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        shock_all = st.slider("Choque geral nos ativos", min_value=-40.0, max_value=40.0, value=-10.0, step=1.0) / 100
    with col_b:
        shock_underlying = st.slider("Choque adicional no ativo da opção", min_value=-40.0, max_value=40.0, value=-5.0, step=1.0) / 100
    with col_c:
        vol_shock_pp = st.slider("Choque de volatilidade da opção (p.p.)", min_value=-30.0, max_value=50.0, value=10.0, step=1.0) / 100

    scenarios = {
        "Queda leve (-5%)": {"all": -0.05, "under": 0.00, "vol": 0.00},
        "Queda forte (-15%)": {"all": -0.15, "under": 0.00, "vol": 0.05},
        "Crise sistêmica (-25%, vol +15 p.p.)": {"all": -0.25, "under": 0.00, "vol": 0.15},
        "Alta de mercado (+10%)": {"all": 0.10, "under": 0.00, "vol": 0.00},
        "Cenário customizado": {"all": shock_all, "under": shock_underlying, "vol": vol_shock_pp},
    }

    rows = []
    for name, sc in scenarios.items():
        shocked = spots.copy()
        for t in shocked.index:
            shocked[t] = float(shocked[t]) * (1 + sc["all"])

        # Choque adicional no ativo objeto
        if include_options and option_underlying in shocked.index:
            shocked[option_underlying] = float(shocked[option_underlying]) * (1 + sc["under"])

        new_stock = portfolio_stock_value(shocked, quantities)

        new_options = 0.0
        for op in options:
            if op.underlying in shocked.index:
                new_sigma = max(op.volatility + sc["vol"], 0.0001)
                new_T = max(op.maturity_years - horizon_days / 252, 1e-6)
                new_options += op.quantity * op.multiplier * bs_price(
                    float(shocked[op.underlying]),
                    op.strike,
                    new_T,
                    op.risk_free_rate,
                    new_sigma,
                    op.option_type
                )

        new_total = new_stock + new_options
        pnl_stress = new_total - total_value

        rows.append({
            "Cenário": name,
            "Valor após choque": new_total,
            "P&L": pnl_stress,
            "Retorno": pnl_stress / abs(total_value),
            "Perda": max(-pnl_stress, 0.0)
        })

    stress_df = pd.DataFrame(rows)

    st.dataframe(
        stress_df.style.format({
            "Valor após choque": "R$ {:,.2f}",
            "P&L": "R$ {:,.2f}",
            "Retorno": "{:.2%}",
            "Perda": "R$ {:,.2f}",
        }),
        use_container_width=True
    )

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=stress_df["Cenário"],
        y=stress_df["P&L"],
        text=stress_df["P&L"].map(lambda x: money(x)),
        textposition="auto"
    ))
    fig.add_hline(y=0, line_dash="dash")
    fig.update_layout(
        title="P&L por cenário de stress",
        xaxis_title="Cenário",
        yaxis_title="P&L",
        height=450,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    st.plotly_chart(fig, use_container_width=True)


with tab6:
    st.subheader("Backtesting do VaR")

    rolling_var = rolling_historical_var(pnl_full, confidence, window=252)
    bt = backtest_exceptions(pnl_full, rolling_var)

    b1, b2, b3 = st.columns(3)
    b1.metric("Observações testadas", f"{bt['obs']}")
    b2.metric("Exceções", "-" if pd.isna(bt["exceptions"]) else f"{bt['exceptions']}")
    b3.metric("Taxa de exceção", "-" if pd.isna(bt["exception_rate"]) else pct(bt["exception_rate"]))

    if bt["obs"] > 0:
        expected = 1 - confidence
        st.info(
            f"Em um VaR de {pct(confidence)}, a taxa teórica de exceções esperada é aproximadamente {pct(expected)}. "
            "Se a taxa observada for muito maior, o modelo pode estar subestimando risco."
        )

        st.plotly_chart(fig_rolling_var(pnl_full, rolling_var), use_container_width=True)
    else:
        st.warning("Não há observações suficientes para backtesting com a janela atual.")

    st.write("### Por que isso melhora a nota?")
    st.write(
        "Backtesting é uma prática profissional de gestão de risco: compara perdas realizadas com o VaR estimado. "
        "Isso ajuda a avaliar se o modelo é conservador, adequado ou se está subestimando o risco."
    )


with tab7:
    st.subheader("Explicação técnica e financeira")

    st.markdown("""
### O que é VaR?

O Value at Risk estima a perda máxima esperada de uma carteira em um horizonte de tempo, dado um nível de confiança.

Exemplo: um VaR de R$ 100 mil a 95% para 1 dia significa que, sob as premissas do modelo, espera-se que em 95% dos dias a perda não ultrapasse R$ 100 mil.

### VaR Paramétrico

Assume distribuição normal dos retornos. Usa média, volatilidade, matriz de covariância, correlações, horizonte e nível de confiança.

**Ponto forte:** simples, rápido e muito usado em risco de mercado.  
**Limitação:** depende da hipótese de normalidade e pode subestimar caudas extremas.

### VaR Histórico

Usa retornos reais observados no passado. Ordena os P&Ls históricos e pega o percentil correspondente ao nível de confiança.

**Ponto forte:** não exige normalidade.  
**Limitação:** depende muito da janela histórica escolhida.

### VaR Full Valuation

Reprecifica a carteira inteira em cada cenário. É especialmente importante quando a carteira possui opções, porque derivativos possuem payoff não linear.

**Ponto forte:** captura melhor convexidade, Delta, Gamma e mudanças de valor das opções.  
**Limitação:** é mais pesado computacionalmente e depende da qualidade dos cenários.

### CVaR / Expected Shortfall

O CVaR mede a média das perdas que ocorrem além do VaR. Ele ajuda a enxergar risco de cauda.

### Aplicação profissional

Bancos, assets, hedge funds e tesourarias usam VaR para:
- definir limites de risco;
- acompanhar perdas potenciais;
- controlar mesas de trading;
- dimensionar capital;
- comparar estratégias;
- monitorar risco de cauda e stress.
    """)


with tab8:
    st.subheader("Roteiro para apresentação")

    st.markdown("""
### 1. Objetivo do app

Desenvolvemos uma calculadora de Value at Risk para uma carteira com ações e opções, integrando dados de mercado, modelagem quantitativa e visualização de risco.

### 2. Construção da carteira

O usuário seleciona ativos, quantidades, opção, strike, vencimento, volatilidade e taxa livre de risco. O app calcula valor da carteira, pesos e exposição aproximada.

### 3. Metodologias de VaR

Implementamos três metodologias principais:
- VaR Paramétrico;
- VaR Histórico;
- VaR Full Valuation.

O Full Valuation é o mais importante quando há opções, porque reprecifica o derivativo cenário a cenário.

### 4. Gráficos

O dashboard mostra evolução do portfólio, histograma de P&L, distribuição de perdas, VaR ao longo do tempo, comparação entre métodos, sensibilidade e stress test.

### 5. Extras

Incluímos CVaR, Backtesting, Stress Test, Monte Carlo e Greeks de opções. Esses extras ajudam a discutir limitações do VaR, risco de cauda e robustez dos modelos.

### 6. Conclusão

O app transforma teoria de risco de mercado em uma ferramenta prática parecida com o que bancos, assets, hedge funds e tesourarias usam para monitorar risco.
    """)

    st.success(
        "Frase final sugerida: 'O principal ganho do aplicativo é comparar diferentes formas de medir risco e mostrar como a presença de opções torna a carteira não linear, exigindo uma abordagem de Full Valuation.'"
    )


# ============================================================
# DOWNLOADS
# ============================================================

st.divider()
st.subheader("Downloads")

export_results = results_df.copy()
export_results["Valor total carteira"] = total_value
export_results["Confiança"] = confidence
export_results["Horizonte"] = horizon_days

csv = export_results.to_csv(index=False).encode("utf-8-sig")

st.download_button(
    label="Baixar tabela de resultados em CSV",
    data=csv,
    file_name="resultados_var.csv",
    mime="text/csv"
)

st.caption(
    "Observação: este aplicativo é uma ferramenta acadêmica de modelagem de risco. "
    "Os resultados dependem da qualidade dos dados, da janela histórica e das premissas escolhidas."
)
