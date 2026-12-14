"""生成分享版附带的亮天空监看 LUT。"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


def bright_sky_lut(folder):
    """供人眼审片的 S-Log3 / S-Gamut3.Cine 到 709 变换。在线性光中减 1.5 档。"""
    from color import rec709, cube
    from io import StringIO

    path = folder / 'AeroStab-SLog3-BrightSky.cube'
    n = 49
    x = np.linspace(0, 1023, n)
    linear = np.where(
        x >= 171.2102946929, 10 ** ((x - 420) / 261.5) * 0.19 - 0.01, (x - 95) * 0.01125 / (171.2102946929 - 95)
    )
    exposed = linear * 2**-1.5
    code = (
        np.where(
            exposed >= 0.01125,
            420 + 261.5 * np.log10(np.maximum(0.00001, exposed + 0.01) / 0.19),
            95 + exposed * (171.2102946929 - 95) / 0.01125,
        )
        / 1023
    )
    b, g, r = np.meshgrid(code, code, code, indexing='ij')
    values = rec709(np.stack((r, g, b), axis=-1))
    out = StringIO()
    out.write(f'TITLE "AeroStab S-Log3 Cine Bright Sky -1.5 EV / Rec.709"\nLUT_3D_SIZE {n}\n')
    np.savetxt(out, values.reshape(-1, 3), fmt='%.7f')
    if not path.exists():
        with path.open('x', encoding='ascii', newline='\n') as f:
            f.write(out.getvalue())
    table, lo, hi = cube(str(path), path.stat().st_mtime_ns)
    np.testing.assert_allclose(table, values, atol=1.0e-6)
    assert (lo == 0).all() and (hi == 1).all()
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='LUT 输出目录')
    folder = parser.parse_args().folder
    folder.mkdir(parents=True, exist_ok=True)
    print(bright_sky_lut(folder))
