import polars as pl
import numpy as np
import pandas as pd
from tqdm import tqdm


"""
Warm up Y
"""

def warm_up_y(df,mode='plr', col='open',vol_col = 'volume', thred=10000):
    if not isinstance(df,pl.DataFrame):
        df = pl.DataFrame(df)
    if mode == 'plr':
        y = profit_loss_ratio(df, col=col,volume_col=vol_col,thred=thred)
    elif mode == 'ret':
        y = np.log(df[col].to_pandas()).diff(thred).shift(-thred-1)
    else:
        raise ValueError("mode must be 'plr' or 'ret'")
    y = np.nan_to_num(y, nan=0.0)
    df = df.with_columns(pl.Series(y).alias(mode))
    return df

def profit_loss_ratio(df: pl.DataFrame, a: float = 0.002, col='open',volume_col='volume',thred=10000) -> pl.DataFrame:
    """
    生成未来“成交量累计达到 thred”窗口的上涨、下跌和盈亏比标签
    df: Polars DataFrame，需要 'a1','b1','vol' 列
    N: 兼容旧签名（不再使用）
    a: 触发阈值（价格单位）
    eps: 防止除零（当前逻辑未用到）
    thred: 累计成交量阈值
    """
    if not isinstance(df,pl.DataFrame):
        df = pl.DataFrame(df)
    
    last_prices = ((df[col].shift(-1))).to_list()
    volumes = df[volume_col].to_list()
    # checking threds
    rng = np.random.default_rng(seed=1)

    thred = 10000 if thred is None else thred

    n = len(last_prices)

    future_up = [np.nan] * n
    future_down = [np.nan] * n
    long_plrs = [0.0] * n
    short_plrs = [0.0] * n

    for i in tqdm(range(n - 1),desc=f'Profit Loss Ratio thred: {thred}',unit='sample',unit_scale=True):
        # 定义未来窗口：从 i+1 起，累计 volume 达到 thred
        start = i + 1
        cum_vol = 0.0
        j = start
        while j < n and cum_vol < thred:
            vj = volumes[j]
            cum_vol += 0.0 if vj is None else float(vj)
            j += 1

        future_window = last_prices[start:j]
        if not future_window or start >= n:
            # 没有未来窗口或越界时，保持NaN值
            future_up[i] = np.nan
            future_down[i] = np.nan
            long_plrs[i] = 0.0
            short_plrs[i] = 0.0
            continue

        P = last_prices[start]
        peak = P
        valley = P
        triggered_up = False
        triggered_down = False

        # 在"成交量累计达到 thred"的窗口内扫描
        for price in future_window:
            # 跳过None值
            if price is None :
                continue
            # 上涨触发与回撤停止（互斥逻辑）
            if not triggered_up and not triggered_down:
                if price/P -1  >= a:
                    triggered_up = True
                    peak = price
                elif price/P -1 <= -a:
                    triggered_down = True
                    valley = price
            elif triggered_up and not triggered_down:
                # 已触发上涨，跟踪峰值并检查回撤
                peak = max(peak, price)
                if price/P -1 <= -a:
                    break
            elif triggered_down and not triggered_up:
                # 已触发下跌，跟踪谷值并检查反弹
                valley = min(valley, price)
                if price/P -1 >= a:
                    break
            
            # 持续更新峰值/谷值
            peak = max(peak, price)
            valley = min(valley, price)

        # 未触发用窗口极值
        if not triggered_up:
            valid_prices = [p for p in future_window if p is not None]
            peak = max(valid_prices) if valid_prices else P
        if not triggered_down:
            valid_prices = [p for p in future_window if p is not None]
            valley = min(valid_prices) if valid_prices else P

        # 检查基准价格是否有效
        if P is None:
            future_up[i] = np.nan
            future_down[i] = np.nan
            long_plrs[i] = 0.0
            short_plrs[i] = 0.0
            continue

        future_up[i] = float(peak) if peak is not None else np.nan
        future_down[i] = float(valley) if valley is not None else np.nan
        long_plrs[i] = float(np.log(peak) - np.log(P)) if peak is not None else 0.0
        short_plrs[i] = float(np.log(P) - np.log(valley)) if valley is not None else 0.0

    # 最后一个样本无未来窗口：保持NaN值
    future_up[-1] = np.nan
    future_down[-1] = np.nan
    long_plrs[-1] = 0.0
    short_plrs[-1] = 0.0


    plrs = np.array(long_plrs) - np.array(short_plrs)
    
    return plrs

"""
Warm up X
"""
def signed(df,col='close',oi_col='open_interest'):
    # 如果开仓 delta OI > 0，权重绝对值为1；如果 delta OI < 0, 减仓，权重绝对值为0.5；如果 delta OI == 0, 无操作，权重绝对值为0
    # 根据close的变动方向决定方向
    dOI = df[oi_col].diff().to_numpy()
    _dir = np.sign(df[col].diff()).to_numpy()
    _s = np.sign(_dir) * np.where(dOI > 0, 1, np.where(dOI < 0, 0.5, 0.0))
    return _s 

def hump_price(df, window=20,close_col='close',volume_col='s_volume'):
    """滚动窗口内成交量峰值对应的价格"""
    close = df[close_col].to_numpy()
    svolume = df[volume_col].to_numpy()
    n = len(close)
    result = [np.nan] * n
    
    for i in range(window, n):
        window_slice = slice(i - window + 1, i + 1)
        prices = close[window_slice]
        volumes = svolume[window_slice]
        
        # 按价格聚合成交量
        price_vol = {}
        for p, v in zip(prices, volumes):
            price_vol[p] = price_vol.get(p, 0) + v
        
        if len(price_vol) < 3:
            continue
            
        # 找最大成交量对应的价格
        max_price = max(price_vol.keys(), key=lambda p: abs(price_vol[p]))
        result[i] = max_price
    
    return result

def hump_volume(df, window=20,close_col='close',volume_col='s_volume'):
    """滚动窗口内最大成交量"""
    close = df[close_col].to_numpy()
    svolume = df[volume_col].to_numpy()
    n = len(close)
    result = [np.nan] * n
    
    for i in range(window, n):
        window_slice = slice(i - window + 1, i + 1)
        prices = close[window_slice]
        volumes = svolume[window_slice]
        
        # 按价格聚合成交量
        price_vol = {}
        for p, v in zip(prices, volumes):
            price_vol[p] = price_vol.get(p, 0) + v
        
        if len(price_vol) < 3:
            continue
            
        # 找最大成交量并计算占比
        max_vol = max(price_vol.values(), key=abs)
        total_abs_vol = sum(abs(v) for v in price_vol.values())
        result[i] = max_vol / total_abs_vol if total_abs_vol != 0 else 0.0 
    
    return result 


def warm_up_x(df,suffix=''):
    # 对指定列进行对数变换并填充nan
    log_cols = ['volume','total_turnover','open','close','high','low','open_interest']

    if suffix:
        log_cols = [col+suffix for col in log_cols]

    for col in log_cols:
        df = df.with_columns([
            pl.when(
                pl.col(col)!=0
            ).then(
                pl.col(col).log()
            ).otherwise(0).alias(col) 
        ])

    # mask every cols inf , -inf values with 0 
        

    s = signed(df)
    sv = s*df[f'volume{suffix}']
    sto = s*df[f'total_turnover{suffix}']
    df = df.with_columns([
        pl.Series(s).alias(f'signed{suffix}'),
        pl.Series(f's_volume{suffix}', sv),
        pl.Series(f's_total_turnover{suffix}', sto)
    ])
    
    # 添加humped特征
    hump_prices = hump_price(df,close_col=f'close{suffix}',volume_col=f'volume{suffix}')
    hump_volumes = hump_volume(df,close_col=f'close{suffix}',volume_col=f'volume{suffix}')
    df = df.with_columns([
        pl.Series(f'hump_price{suffix}', hump_prices),
        pl.Series(f'hump_volume{suffix}', hump_volumes)
    ])
    
    # # 添加滚动60分钟vwap => close*volume/sum(volume)
    # df = df.with_columns([
    #     ((pl.col(f'close{suffix}')*pl.col(f'volume{suffix}')).rolling_sum(window_size=60)/pl.col(f'volume{suffix}').rolling_sum(window_size=60)).alias(f'vwap60{suffix}')
    # ])

    # # 添加滚动30分钟vwap => close*volume/sum(volume)
    # df = df.with_columns([
    #     ((pl.col(f'close{suffix}')*pl.col(f'volume{suffix}')).rolling_sum(window_size=30)/pl.col(f'volume{suffix}').rolling_sum(window_size=60)).alias(f'vwap30{suffix}')
    # ])

    return df

def warm_up_x_multicontract(df,):
    """
    多合约同时挖掘,
        主力合约的列明后缀 _main, _sub1, _sub2; 
    """
    df = warm_up_x(df,suffix='') # 指数合约
    print('index warm up done')
    df = warm_up_x(df,suffix='_main')
    print('main warm up done')
    df = warm_up_x(df,suffix='_sub1')
    print('sub1 warm up done')
    df = warm_up_x(df,suffix='_sub2')
    print('sub2 warm up done')
    return df

"""
warm
"""

# 为了降低对单品种的过拟合风险并提高泛化能力，混合所有品种的数据
def warm_up_input(dfs):
    for i, df in enumerate(dfs):
        if not isinstance(df,pl.DataFrame):
            df = pl.DataFrame(df)
        df = warm_up_y(df, mode='plr')
        df = warm_up_x(df)

        dfs[i] = df
    warmed = pl.concat(dfs, how='vertical')
    warmed = warmed.sort(['code','datetime'])
    return warmed.to_pandas().reset_index(drop=True)

def warm_up_input_multicontract(df,trade_col='open',vol_col='volume',thred=10000):
    if not isinstance(df,pl.DataFrame):
        df = pl.DataFrame(df)

    if df.filter(df['close_sub2'].is_null()).is_empty() == False or df.filter(df['close_sub1'].is_null()).is_empty() == False or df.filter(df['close_main'].is_null()).is_empty() == False:
        print(f"{df['code']} has 0 in close_sub2 or close_sub1 or close_main")
        raise ValueError(f"{df['code']} has 0 in close_sub2 or close_sub1 or close_main")
    
    df = df.with_columns(
        pl.col('open_interest_sub2').fill_null(0).alias('open_interest_sub2'),
        pl.col('open_interest_sub1').fill_null(0).alias('open_interest_sub1'),
        pl.col('open_interest_main').fill_null(0).alias('open_interest_main'),
    )


    # 计算权重
    df = df.with_columns([
        (pl.col('open_interest_main') /( pl.col('open_interest_main') + pl.col('open_interest_sub1') + pl.col('open_interest_sub2') )).alias('w_main'),
        (pl.col('open_interest_sub1') /( pl.col('open_interest_main') + pl.col('open_interest_sub1') + pl.col('open_interest_sub2') )).alias('w_sub1'),
        (pl.col('open_interest_sub2') /( pl.col('open_interest_main') + pl.col('open_interest_sub1') + pl.col('open_interest_sub2') )).alias('w_sub2'),
    ])

    expressions = []
    for col in ['open', 'high', 'low', 'close']:
        expr = (pl.col(f"{col}_main") * pl.col('w_main') + 
                pl.col(f"{col}_sub1") * pl.col('w_sub1') + 
                pl.col(f"{col}_sub2") * pl.col('w_sub2')).alias(col)
        expressions.append(expr)
    df = df.with_columns(expressions)

    expressions = []
    for col in ['volume','total_turnover','open_interest']:
        expr = (pl.col(f"{col}_main") + pl.col(f"{col}_sub1") + pl.col(f"{col}_sub2")).alias(col)
        expressions.append(expr)
    df = df.with_columns(expressions)

    df = df.with_columns(
        [
            (pl.col(col+"_main") + pl.col(col+"_sub1") + pl.col(col+"_sub2")).alias(col) 
            for col in ['volume','total_turnover','open_interest']
        ] 
    )



    df = warm_up_y(df,col=trade_col,vol_col=vol_col, mode='ret',thred=30)
    df = warm_up_y(df,col=trade_col,vol_col=vol_col, mode='plr',thred=thred)
    df = warm_up_x(df,suffix='') # 指数合约
    print('index warm up done')
    df = warm_up_x(df,suffix='_main')
    print('main warm up done')
    df = warm_up_x(df,suffix='_sub1')
    print('sub1 warm up done')
    df = warm_up_x(df,suffix='_sub2')
    print('sub2 warm up done')

    df = df.sort(['code','datetime'])
    return df.to_pandas().reset_index(drop=True)

def filter_df(
    df: pd.DataFrame,
    code_col: str = "code",
    label_col: str = "plr",
    drop_last: int = 100,
) -> pd.DataFrame:
    """
    对 Pandas DataFrame 进行筛选：
    1. 按 [start, end) 过滤日期；
    2. 对每个品种去掉尾部 drop_last 行的标签（改为 NaN）。
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("filter_df 需要 Pandas DataFrame")

    out = df.copy()

    out.loc[out.groupby(code_col).tail(drop_last).index,label_col] = np.nan

    return out.reset_index(drop=True)

if __name__ == "__main__":
    import os 
    from setup import DATA_PTH
    pth = DATA_PTH

    # 1. Normal single contract
    # dfs=[]
    # for code in ['IM','IC','IF','IH']:
    #     df_raw = pd.read_parquet(os.path.join(pth,f"{code}.parquet"))
    #     df_raw['code'] = code
    #     dfs.append(df_raw)

    # df = warm_up_input(dfs)
    # df = filter_df(df,code_col='code',date_col='trading_date',label_col='plr',drop_last=100,
    #             start='2017-01-01',end='2023-06-01')
    # df.to_parquet(os.path.join(pth,'df_gpu.parquet'))

    # 2. Multi contract
    for code in ['IH','IF']:
        df_raw = pd.read_parquet(os.path.join(pth,'gp',f"{code}_cache.parquet"))
        if 'trading_date' not in df_raw.columns:
            df_raw['trading_date'] = pd.to_datetime(df_raw['date'],format='%Y%m%d')
        df_raw['code'] = code
        df = warm_up_input_multicontract(df_raw,trade_col='open_main',vol_col='volume_main',thred=5000) # 因为是主力合约，所以thred设置为5000，原来是10000 （基本对应30分钟的趋势）
        drop_last = 100 
        df.loc[df.groupby('code').tail(drop_last).index,'plr'] = np.nan
        df.loc[df.groupby('code').tail(drop_last).index,'ret'] = np.nan
        df.to_parquet(os.path.join(pth,'gp',f"{code}_gpu.parquet"))