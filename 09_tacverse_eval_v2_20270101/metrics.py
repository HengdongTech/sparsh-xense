"""明确区分零误差和无有效样本。"""
import numpy as np

def safe_ratio(num, den):
    return float(num/den) if den else None

def saturation_mask(delta):
    """输入为原始 uint8 图像先转有符号整数后相减，不对归一化小数设阈值。"""
    delta=np.asarray(delta)
    if delta.dtype.kind!='i':
        raise TypeError("差分必须是有符号整数")
    return (delta < -127) | (delta > 128)

def psnr(sse, count):
    """PSNR 分母按通道值计数。完美重建明确记成字符串以便导出严格 JSON。"""
    if count == 0:
        return None
    return float(10*np.log10(255**2*count/sse)) if sse else "+inf"

def summary(rows):
    from markers import summarize
    result=summarize(rows)
    for key in ('mae','seam','seam_gap','seam_ref'):
        result[key]=safe_ratio(sum(row[key] for row in rows), len(rows))
    for key in ('roi_n','roi_sse','roi_sum','miss','extra','n_det','false_motion','static'):
        result['total_'+key]=sum(row[key] for row in rows)
    result['psnr']=psnr(sum(row['mse'] for row in rows), len(rows))
    result['roi_mae']=safe_ratio(result['total_roi_sum'],result['total_roi_n'])
    result['roi_psnr']=psnr(result['total_roi_sse'],result['total_roi_n'])
    for key in ('small','large'):
        n,m,s=[sum(row[key][i] for row in rows) for i in range(3)]
        result[key]=[n,m,safe_ratio(s,m)]
    return result
