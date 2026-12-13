"""StudentLife Lab, with nine pages backed by the final notebook's outputs."""
import logging

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core import (ACTIVITY, GROUP, LABELS, SHA, SLEEP, SOURCE, STRESS, STRESS_ORDER, TARGET,
                  USAGE, load_data, load_pipeline, load_results)

st.set_page_config(page_title="StudentLife Lab",page_icon=":material/analytics:",layout="wide")
st.markdown("""
<style>
.stMainBlockContainer{max-width:1260px;padding-top:2.65rem}
[data-testid="stSidebar"]{background:#eaf2f5}
[data-testid="stMetric"]{background:white;border:1px solid #dfe9ee;border-radius:12px;padding:.7rem}
[data-testid="stPlotlyChart"]{background:white;border:1px solid #dfe9ee;border-radius:12px;padding:.3rem}
h1,h2,h3{letter-spacing:-.035em}
@media(max-width:750px){.stMainBlockContainer{padding-left:1rem;padding-right:1rem}}
</style>
""", unsafe_allow_html=True)

PAGES = ["Overview","Dataset Explorer","Exploratory Data Analysis","Data Quality & Preprocessing",
         "Model Comparison","Score Prediction Lab","Model Evaluation & Error Analysis",
         "Research Insights & Recommendations","About & Methodology"]
TEAL, NAVY, AMBER = "#007e76", "#315881", "#aa6024"


@st.cache_data(show_spinner=False)
def sources():
    return (*load_data(), *load_results())


@st.cache_resource(show_spinner=False)
def fitted(key, fingerprint):
    return load_pipeline(key, fingerprint)


def chart(fig, key):
    fig.update_layout(template="plotly_white", height=355, margin=dict(t=48,l=22,r=25,b=35),
                      colorway=[TEAL,NAVY,AMBER], legend=dict(orientation="h"))
    st.plotly_chart(fig, key=key, width="stretch", config={"displaylogo":False})


def cards(values):
    for col,(key,val) in zip(st.columns(len(values)),values,strict=True):
        col.metric(key,val)


def table(frame):
    st.dataframe(frame,width="stretch",hide_index=True)


def csv_download(label, frame, filename):
    st.download_button(label,frame.to_csv(index=False).encode("utf-8-sig"),filename,"text/csv",on_click="ignore")


def filtered(df, key):
    l,r = st.columns(2)
    platform = l.multiselect("Platform utama",sorted(df["Most_Used_Platform"].dropna().unique()),key=f"{key}_platform")
    level = r.multiselect("Jenjang pendidikan",sorted(df["Academic_Level"].dropna().unique()),key=f"{key}_level")
    if platform:
        df=df[df["Most_Used_Platform"].isin(platform)]
    if level:
        df=df[df["Academic_Level"].isin(level)]
    return df


def model_selector(prefix, only_scenario=False):
    options=list(meta["selected"])
    scenario=st.selectbox("Set fitur",options,index=len(options)-1,key=f"{prefix}_scenario")
    sub=scores[scores.Scenario.eq(scenario)]
    if only_scenario:
        return scenario,sub
    names=sub.Model.tolist()
    model=st.selectbox("Algoritma",names,index=names.index(meta["selected"][scenario]),key=f"{prefix}_model")
    return scenario,sub.loc[sub.Model.eq(model)].iloc[0]


def overview():
    st.title("StudentLife Lab")
    st.write("Bagaimana kebiasaan digital dan aktivitas harian membantu memperkirakan skor yang tercatat dalam dataset?")
    scenario=list(meta["selected"])[-1]
    name=meta["selected"][scenario]
    chosen=scores.loc[scores.Scenario.eq(scenario)&scores.Model.eq(name)].iloc[0]
    cards([("Baris sumber",f"{len(raw):,}"),("Baris analisis",f"{len(clean):,}"),("Variabel",str(len(raw.columns))),
           ("Catatan uji",str(meta["test"]))])
    st.subheader(f"{name} dengan sembilan fitur")
    cards([("MAE uji",f"{chosen['MAE uji']:.3f} poin"),("RMSE uji",f"{chosen['RMSE uji']:.3f} poin"),
           ("R² uji",f"{chosen['R² uji']:.3f}")])
    st.info("Demonstrasi akademis. Skor dataset tidak digunakan untuk diagnosis, skrining, atau keputusan individual.")
    st.write(f"Median penggunaan media sosial **{clean[USAGE].median():.1f} jam/hari**. Korelasi Spearman dengan skor **{clean[USAGE].corr(clean[TARGET],method='spearman'):.2f}**.")
    st.caption("Buka Dataset Explorer untuk data, Model Comparison untuk metrik, atau Score Prediction Lab untuk skenario hipotetis.")
    st.write("**Kelompok 6**", ", ".join(GROUP))


def explorer():
    st.write(f"Shiva Singh · versi 1 · 4 Juni 2026 · {len(raw):,} × {len(raw.columns)}. [Sumber Kaggle]({SOURCE})")
    version=st.radio("Versi data",["CSV asli","Setelah pembersihan"],horizontal=True)
    view=filtered(raw if version=="CSV asli" else clean,"data")
    cols=st.multiselect("Kolom yang ditampilkan",list(LABELS),default=list(LABELS))
    query=st.text_input("Cari teks pada kolom yang dipilih")
    if not cols:
        st.info("Pilih minimal satu kolom.")
        return
    if query.strip():
        hit=view[cols].astype("string").apply(lambda col:col.str.contains(query.strip(),case=False,regex=False,na=False))
        view=view[hit.any(axis=1)]
    st.write(f"**{len(view):,} catatan sesuai pilihan**")
    if view.empty:
        st.info("Tidak ada catatan pada kombinasi ini.")
    else:
        table(view[cols])
        csv_download("Unduh data terpilih",view[cols],"studentlife-filter.csv")
        with st.expander("Statistik deskriptif"):
            table(view[cols].describe(include="all").T.reset_index().rename(columns={"index":"Variabel"}))
    with st.expander("Kamus data · 13 variabel"):
        table(pd.DataFrame([{"Variabel":k,"Arti":v,"Tipe":profile["dtypes"][k]} for k,v in LABELS.items()]))


def eda():
    d=filtered(clean,"eda")
    st.caption(f"Grafik mengikuti filter dan memuat {len(d):,} catatan dari {len(clean):,} baris analisis.")
    if d.empty:
        st.info("Tidak ada data pada kombinasi ini.")
        return
    l,r=st.columns(2)
    with l:
        field=st.selectbox("Lihat distribusi",["Age","Academic_Level","Most_Used_Platform","Purpose_Of_Use",USAGE,TARGET],format_func=LABELS.get)
        if pd.api.types.is_numeric_dtype(d[field]):
            fig=px.histogram(d,x=field,labels=LABELS,title=LABELS[field])
        else:
            cnt=d[field].value_counts().rename_axis(field).reset_index(name="Jumlah")
            fig=px.bar(cnt,x="Jumlah",y=field,orientation="h",labels=LABELS,title=LABELS[field])
            fig.update_yaxes(autorange="reversed")
        chart(fig,"distribution")
    with r:
        x=st.selectbox("Bandingkan skor dengan",[USAGE,SLEEP],format_func=LABELS.get)
        chart(px.scatter(d,x=x,y=TARGET,labels=LABELS,opacity=.35,title="Hubungan dengan skor tercatat"),"relation")
        rho=d[x].corr(d[TARGET],method="spearman")
        st.caption(f"Spearman {rho:+.2f} pada subset ini." if np.isfinite(rho) else "Korelasi tidak terdefinisi pada subset ini.")
    l,r=st.columns(2)
    with l:
        corr=d.select_dtypes("number").corr(method="spearman").rename(index=LABELS,columns=LABELS)
        chart(px.imshow(corr,text_auto=".2f",zmin=-1,zmax=1,color_continuous_scale="RdBu_r",title="Korelasi Spearman"),"correlation")
    with r:
        chart(px.box(d,x=STRESS,y=TARGET,labels=LABELS,category_orders={STRESS:STRESS_ORDER},title="Skor menurut label stres dari CSV"),"stress")
        st.caption("Perbedaan kelompok menunjukkan asosiasi observasional. Skor dan label stres mempunyai definisi terpisah.")


def quality():
    audit=profile["audit"]
    cards([("Sel kosong sumber",str(audit["missing"])),("Duplikat eksak",str(audit["duplicate_rows"])),
           ("Durasi negatif",str(audit["negative_activity"])),("Baris analisis",f"{len(clean):,}")])
    table(pd.DataFrame({"Kolom":raw.columns,"Missing asli":raw.isna().sum().values,
                        "Missing sebelum imputasi":clean.isna().sum().values}))
    l,r=st.columns(2)
    with l:
        table(pd.Series(profile["domain_checks"],name="Jumlah").rename_axis("Pemeriksaan").reset_index())
        table(pd.Series(profile["flagged_iqr"],name="Ditandai IQR").rename_axis("Variabel").reset_index())
    with r:
        diagram=px.box(raw,x=ACTIVITY,labels=LABELS,title="Durasi aktivitas sebelum pembersihan",points="outliers")
        diagram.add_vline(x=0,line_dash="dash")
        chart(diagram,"quality")
    st.write("Hapus pengulangan identik → ubah durasi negatif menjadi missing → pisahkan profil digital → fit pipeline pada data latih.")
    st.write("Imputasi median untuk angka, modus untuk kategori, one-hot encoding, dan scaling khusus Ridge. Pagar IQR sebagai penanda audit.")
    for name in meta["selected"]:
        st.caption(f"{name} — {', '.join(meta['models'][scores.loc[scores.Scenario.eq(name),'key'].iloc[0]]['features'])}")
    st.caption("Pengelompokan profil identik dan transformasi di dalam fold mengurangi risiko kebocoran antarpartisi.")


def comparison():
    scenario,sub=model_selector("compare",True)
    ranked=sub.sort_values("MAE validasi").reset_index(drop=True)
    ranked.insert(0,"Peringkat CV",np.arange(1,len(ranked)+1))
    st.write(f"**Pilihan berdasarkan MAE CV:** {meta['selected'][scenario]}")
    table(ranked.drop(columns=["key","Scenario"]).round(4))
    selected=ranked.melt(id_vars="Model",value_vars=["MAE latih","MAE validasi","MAE uji"],var_name="Partisi",value_name="MAE")
    chart(px.bar(selected,x="MAE",y="Model",color="Partisi",orientation="h",barmode="group",title="Galat antarmodel dan partisi"),"comparison")
    st.caption("MAE, RMSE dan MSE yang lebih kecil berarti galat lebih kecil. Selisih CV–latih menunjukkan gap generalisasi internal.")
    csv_download("Unduh metrik skenario",ranked,"model-comparison.csv")


def prediction():
    scenario,row=model_selector("predict")
    key=row["key"]
    settings=meta["models"][key]
    features=settings["features"]
    l,r=st.columns([1.15,1],gap="large")
    with l,st.form(f"profile_{key}"):
        st.subheader("Profil hipotetis")
        controls=st.columns(2)
        values={}
        for i,field in enumerate(features):
            widget=controls[i%2]
            series=clean[field].dropna()
            if pd.api.types.is_numeric_dtype(series):
                if field in {"Age","Daily_Unlocks"}:
                    num=widget.number_input(LABELS[field],value=int(series.median()),step=1)
                else:
                    num=widget.number_input(LABELS[field],value=float(series.median()),step=.1)
                values[field]=num
            else:
                cats=sorted(series.unique())
                values[field]=widget.selectbox(LABELS[field],cats,index=cats.index(series.mode().iloc[0]))
        submitted=st.form_submit_button("Estimasi skor",type="primary")
    with r:
        st.subheader("Estimasi skor dataset")
        if submitted:
            st.session_state.pop("prediction",None)
            invalid=[LABELS[f] for f,v in values.items() if pd.api.types.is_numeric_dtype(clean[f])
                     and (not np.isfinite(v) or not clean[f].min()<=v<=clean[f].max()
                          or (f in {"Age","Daily_Unlocks"} and not float(v).is_integer()))]
            if invalid:
                st.warning("Angka di luar rentang observasi atau kolom hitungan tidak bulat. "+", ".join(invalid))
            else:
                try:
                    estimator=fitted(key,settings["sha256"])
                    result=float(estimator.predict(pd.DataFrame([values],columns=features))[0])
                    st.session_state.prediction=(key,result,values)
                except (OSError,ValueError,EOFError):
                    st.error("Pipeline tidak dapat dipakai. Periksa folder models dan metadata.")
        saved=st.session_state.get("prediction")
        if saved and saved[0]==key:
            st.metric("Skor estimasi",f"{saved[1]:.2f}")
            table(pd.DataFrame({"Masukan":[LABELS[name] for name in saved[2]],
                                "Nilai":[str(value) for value in saved[2].values()]}))
        st.caption(f"{row['Model']} · {scenario} · MAE uji {row['MAE uji']:.3f} · RMSE {row['RMSE uji']:.3f}")
        st.info("Skor adalah keluaran model untuk input hipotetis. Perubahan input memperlihatkan respons model dan tidak mengukur efek intervensi.")


def errors():
    scenario,row=model_selector("error")
    r=pred[pred.key.eq(row["key"])].copy()
    r["residual"]=r.predicted-r.actual
    r["absolute_error"]=r.residual.abs()
    base=scores[scores.Scenario.eq(scenario)&scores.Model.eq("Baseline median")].iloc[0]["MAE uji"]
    alternate=scores[~scores.Scenario.eq(scenario)&scores.Model.eq(row["Model"])].iloc[0]["MAE uji"]
    cards([("MAE uji",f"{row['MAE uji']:.3f}"),("Penurunan terhadap baseline",f"{(1-row['MAE uji']/base):.1%}"),
           ("MAE pada set fitur lain",f"{alternate:.3f}")])
    table(pd.DataFrame([row.drop(labels=["key"])]).round(4))
    l,b=st.columns(2)
    with l:
        f=px.scatter(r,x="actual",y="predicted",opacity=.4,title="Skor aktual vs estimasi",labels={"actual":"Aktual","predicted":"Estimasi"})
        lo,hi=min(r.actual.min(),r.predicted.min()),max(r.actual.max(),r.predicted.max())
        f.add_scatter(x=[lo,hi],y=[lo,hi],mode="lines",name="Prediksi tepat")
        f.update_yaxes(scaleanchor="x",scaleratio=1)
        chart(f,"actual")
    with b:
        fig=px.histogram(r,x="residual",nbins=25,title="Distribusi residual · analisis tambahan",labels={"residual":"Prediksi dikurangi aktual"})
        fig.add_vline(x=0,line_dash="dash")
        chart(fig,"residual")
    section=r.assign(Rentang=pd.qcut(r.actual,4,duplicates="drop").astype(str))
    table(section.groupby("Rentang",sort=False).agg(Catatan=("actual","size"),
                      Galat_bertanda=("residual","mean"),MAE=("absolute_error","mean")).sort_index().round(4).reset_index())
    st.subheader("Kontribusi prediktif fitur aktivitas harian")
    st.caption("Permutation importance pada Random Forest tuned (120 pohon, min_samples_leaf=3) di 993 catatan holdout: kenaikan MAE setelah fitur diacak 50 kali. Ini mengukur ketergantungan model pada fitur, bukan efek kausal.")
    importance_view=importance.rename(columns={"Feature":"Fitur","Importance_MAE_Increase":"Kenaikan MAE rata-rata (poin)","Permutation_SD":"SD antarpermutasi (poin)"})
    plot_view=importance_view.sort_values("Kenaikan MAE rata-rata (poin)")
    plot_view=plot_view.assign(Fitur=plot_view["Fitur"].replace({"Sleep_Hours_Per_Night":"Durasi tidur","Study_Hours":"Durasi belajar","Physical_Activity_Hours":"Aktivitas fisik"}))
    imp_fig=px.bar(plot_view,x="Kenaikan MAE rata-rata (poin)",y="Fitur",orientation="h",error_x="SD antarpermutasi (poin)",title="Kenaikan MAE setelah fitur diacak")
    chart(imp_fig,"daily_feature_importance")
    table(importance_view.round(4))
    st.caption("Ablation tuned: tanpa tidur, MAE uji naik 0,0566 poin; tanpa belajar naik 0,0051; tanpa aktivitas fisik MAE uji turun 0,0036 poin. Ranking berlaku pada model dan holdout ini, bukan bukti sebab-akibat.")
    table(ablation.rename(columns={"Condition":"Kondisi","MAE_CV":"MAE CV","MAE_test":"MAE uji","Delta_MAE_test_vs_full":"Delta MAE uji vs lengkap"}).round(4))
    st.subheader("Hasil grid search Random Forest")
    table(tuning.round(4))
    st.caption("Tuning memakai GroupKFold lima fold pada data latih saja; holdout dipakai sekali untuk evaluasi akhir.")
    st.subheader("Uji sensitivitas Ridge terhadap level stres")
    table(proxy.round(4))
    st.caption("MAE latih lebih rendah daripada CV dapat menandai optimisme latih. Kinerja uji mengukur generalisasi internal pada CSV ini.")
    csv_download("Unduh prediksi holdout",r,"prediksi-holdout.csv")


def research():
    st.markdown("""
### Bukti yang berguna
Durasi penggunaan berasosiasi negatif dengan skor dalam snapshot, sementara durasi tidur berasosiasi positif. Hubungan peringkat tidak menetapkan urutan waktu. Orben dan Przybylski (2019) melaporkan hubungan kecil pada sampel dan instrumen lain. Braghieri et al. (2022) menguji perluasan Facebook dengan desain kuasi-eksperimental, sehingga hasilnya menjawab pertanyaan yang berbeda.

### Implikasi untuk pengguna
Pengajar dapat memakai perbedaan performa baseline dan model untuk mendiskusikan desain evaluasi. Peneliti dapat menilai kesalahan per rentang skor sebelum menyusun studi independen. Pengelola program kesejahteraan dapat menggunakan temuan agregat sebagai bahan hipotesis untuk survei yang tervalidasi.
""")
    st.markdown("[Orben dan Przybylski](https://doi.org/10.1038/s41562-018-0506-1) · [Braghieri et al.](https://doi.org/10.1257/aer.20211218) · [WHO-5](https://www.who.int/publications/m/item/WHO-UCN-MSD-MHE-2024.01)")


def about():
    for name in GROUP:
        st.write(name)
    st.write(f"[Kaggle, Shiva Singh, versi 1]({SOURCE})")
    st.code(SHA,language=None)
    st.write(f"GroupShuffleSplit seed {meta['seed']} · GroupKFold {meta['folds']} fold · "
             f"{meta['train']:,} latih dan {meta['test']:,} uji. Pemilihan memakai MAE CV.")
    st.write("Range skor berasal dari CSV. Instrumen psikologis, sampling, urutan waktu, dan validasi eksternal belum terdokumentasi.")
    st.caption("Jalankan build_artifacts.py untuk mereproduksi pipeline dan artefak dari notebook asli.")
    st.json(meta["environment"])


page=st.sidebar.radio("Navigasi",PAGES)
st.sidebar.caption("Kelompok 6 · IS389 dan IS388")
try:
    raw,clean,meta,scores,pred,proxy,band,profile,importance,ablation,tuning=sources()
except (OSError,ValueError,KeyError):
    logging.exception("StudentLife assets could not be loaded")
    st.error("Data atau artefak belum siap. Jalankan build_artifacts.py dari folder proyek.")
    st.stop()
if page!="Overview":
    st.title(page)
dict(zip(PAGES,[overview,explorer,eda,quality,comparison,prediction,errors,research,about],strict=True))[page]()

