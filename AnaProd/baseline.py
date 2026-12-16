from FLAF.Common.Utilities import *

channels = ["muMu"]
leg_names = ["Electron", "Muon", "Tau"]


def LowerMassCut(df, p4_cols=["p4"], cut_value=50):
    for p4_col in p4_cols:
        df = df.Define(f"m_mumu_{p4_col}", f"(mu1_{p4_col}+mu2_{p4_col}).M()")
    masses_cut = " || ".join([f"m_mumu_{p4_col} > {cut_value}" for p4_col in p4_cols])
    df = df.Filter(masses_cut, masses_cut)
    return df


def LeptonsSelection(df):
    ### muon selection: corrected pT > 10 GeV, |eta| < 2.4, medium ID, FSR-corrected PF Iso < 0.25 ###
    cols = set(df.GetColumnNames())
    if "Muon_pfRelIso04_all_fsrCorr" in cols:
        df = df.Define("Muon_newIso", "Muon_pfRelIso04_all_fsrCorr")
    else:
        df = df.Define("Muon_newIso", "Muon_pfRelIso04_all")

    df = df.Define(
        "Muon_acceptanceSel",
        "v_ops::pt(Muon_p4) > 10 && abs(v_ops::eta(Muon_p4)) < 2.4",
    )
    df = df.Define(
        "Muon_idIsoSel",
        "Muon_mediumId && Muon_newIso < 0.25",
    )
    df = df.Define("Muon_selectedIdx", "Muon_idx[Muon_acceptanceSel && Muon_idIsoSel]")
    df = df.Filter("Muon_selectedIdx.size()==2", "n_muons=2")
    df = df.Define(
        "Muon_selectedIdxSorted",
        """
                    auto indices = Muon_selectedIdx;
                    if(Muon_p4[indices[1]].pt() > Muon_p4[indices[0]].pt())
                        std::swap(indices[0], indices[1]);
                    return indices; """,
    )
    df = df.Define("mu1_idx", "Muon_selectedIdxSorted[0]")
    df = df.Define("mu2_idx", "Muon_selectedIdxSorted[1]")

    ### additional-muon veto (Round 2 sync): pT > 10, |eta| < 2.4, global||tracker, mediumId, miniIso < 0.4 ###
    df = df.Define(
        "Muon_extraVetoSel",
        "(Muon_idx != mu1_idx) && (Muon_idx != mu2_idx) && v_ops::pt(Muon_p4) > 10 && abs(v_ops::eta(Muon_p4)) < 2.4 && (Muon_isGlobal || Muon_isTracker) && Muon_mediumId && Muon_miniPFRelIso_all < 0.4",
    )
    df = df.Define(
        "n_extraMuons", "static_cast<int>(Muon_idx[Muon_extraVetoSel].size())"
    )
    df = df.Define("no_extra_muons", "n_extraMuons == 0")

    ### additional-electron veto (Round 2 sync): pT > 10 (eleES), |eta| < 2.5, outside ECAL crack, WP80, miniIso < 0.4 ###
    df = df.Define(
        "Electron_B0_veto",
        "v_ops::pt(Electron_p4) > 10 && abs(v_ops::eta(Electron_p4)) < 2.5 && !(abs(Electron_superclusterEta) > 1.4442 && abs(Electron_superclusterEta) < 1.566) && Electron_mvaIso_WP80 && Electron_miniPFRelIso_all < 0.4",
    )
    df = df.Filter("Electron_idx[Electron_B0_veto].size() == 0", "No extra electrons")
    return df


def LeptonsSelection_dev(df):
    df = df.Define(
        "Muon_B0", f"""(v_ops::pt(Muon_p4) > 15 && abs(v_ops::eta(Muon_p4)) < 2.4)"""
    )
    big_ID_OR = "(Muon_looseId || Muon_mvaLowPt > -0.6)"
    big_Iso_OR = "(Muon_pfIsoId >= 2 || Muon_miniIsoId >= 1 ||  Muon_miniPFRelIso_all <= 0.4 || Muon_pfRelIso04_all <= 0.25)"
    big_ID_Iso_OR = f"({big_ID_OR} || {big_Iso_OR})"
    df = df.Define("Big_ID_Iso_OR", big_ID_Iso_OR)
    df = df.Filter(
        "Muon_idx[Muon_B0 && Big_ID_Iso_OR].size()==2",
        "Consider events with exactly 2 muons",
    )
    df = df.Define("mu1_idx", "Muon_idx[Muon_B0 && Big_ID_Iso_OR][0]")
    df = df.Define("mu2_idx", "Muon_idx[Muon_B0 && Big_ID_Iso_OR][1]")

    ### electron veto ###
    df = df.Define(
        "Electron_B0_veto",
        f"""v_ops::pt(Electron_p4) > 20 && abs(v_ops::eta(Electron_p4)) < 2.5  && ( Electron_mvaIso_WP90 == true )""",
    )  # && abs(Electron_dz) < 0.2 && abs(Electron_dxy) < 0.024 --> to add?
    df = df.Filter("Electron_idx[Electron_B0_veto].size() == 0", "No extra electrons")
