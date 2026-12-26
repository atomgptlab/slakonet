"""
si_wannier_Si.py -- DFT+Wannier vs SlakoNet band comparison for silicon
(main text, "Comparison to a DFT+Wannier baseline").

Downloads the JARVIS Wannier tight-binding Hamiltonian for Si (JVASP-1002),
computes its band structure along the high-symmetry path, and compares to
SlakoNet on the same path. The two models use different bases (a 16-function
disentangled Wannier set vs the SlakoNet sp3d5 basis), so only
basis-independent features are compared quantitatively: the valence bandwidth
and the deep s-band binding energy.

Run:  python si_wannier_Si.py
Out:  si_baseline.json   (downloads ~the Wannier file; needs network)
"""

import io
import json
import tempfile
import zipfile
import numpy as np
import requests

from common import slako_eig_grid

JID = "JVASP-1002"


def main():
    from jarvis.db.figshare import data
    from jarvis.core.atoms import Atoms
    from jarvis.core.kpoints import Kpoints3D
    from jarvis.io.wannier.outputs import WannierHam

    entry = next(x for x in data("dft_3d") if str(x["jid"]) == JID)
    atoms = Atoms.from_dict(entry["atoms"])
    url = next(
        rf.split(",")[2].strip()
        for rf in entry["raw_files"]
        if isinstance(rf, str) and rf.startswith("WANN,")
    )

    z = zipfile.ZipFile(io.BytesIO(requests.get(url, timeout=120).content))
    jn = next((n for n in z.namelist() if n.endswith(".json")), None)
    efermi = (
        float(json.loads(z.read(jn).decode())["info_mesh"]["efermi"])
        if jn
        else 0.0
    )
    path = tempfile.mktemp(suffix="_hr.dat")
    open(path, "w").write(z.read("wannier90_hr.dat").decode())
    w = WannierHam(filename=path)
    print(f"nwan={w.nwan}  efermi={efermi:.4f}")

    kp = Kpoints3D().kpath(atoms=atoms, line_density=12)
    kf = np.array(kp.kpts)

    wann = np.array(w.band_structure_eigs(kpath=kf.tolist(), efermi=efermi))
    if wann.shape[0] != len(kf):
        wann = wann.T  # -> (nk, nb)

    recip = atoms.lattice.reciprocal_lattice().matrix
    # SlakoNet on the same path: reuse slako_eig_grid's machinery by passing the  # noqa: E501
    # path's cartesian k-points through kpts_to_klines (see common.slako_eig_grid).  # noqa: E501
    import torch
    from slakonet.optim import default_model, kpts_to_klines
    from slakonet.atoms import Geometry
    from slakonet.main import generate_shell_dict_upto_Z65

    kcart = (kf @ recip).tolist()
    if len(kcart) % 2 == 1:
        kcart.append(kcart[-1])
    model = default_model()
    sh = generate_shell_dict_upto_Z65()
    geo = Geometry.from_ase_atoms([atoms.ase_converter()])
    klines = kpts_to_klines(kcart, default_points=2)
    with torch.no_grad():
        props, ok = model.compute_multi_element_properties(
            geometry=geo,
            shell_dict=sh,
            klines=klines,
            get_fermi=True,
            with_eigenvectors=False,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
    sk = props["eigenvalues"].detach().cpu().numpy().squeeze(0)[: len(kf)]

    def valence_width(E, nv=4):
        Es = np.sort(E, axis=1)[:, :nv]
        return float(Es.max() - Es.min()), float(
            Es.min()
        )  # width, deep s-band

    vw_w, sb_w = valence_width(wann)
    vw_s, sb_s = valence_width(sk)
    out = {
        "nwan": int(w.nwan),
        "nb_slako": int(sk.shape[1]),
        "valence_width_wannier_eV": round(vw_w, 2),
        "valence_width_slako_eV": round(vw_s, 2),
        "deep_sband_wannier_eV": round(sb_w, 2),
        "deep_sband_slako_eV": round(sb_s, 2),
    }
    print(json.dumps(out, indent=2))
    json.dump(out, open("si_baseline.json", "w"))


if __name__ == "__main__":
    main()
