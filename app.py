from pathlib import Path
import json
import pandas as pd
import streamlit as st
from inference import LABELS, sample, load_model, predict

ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='MRI Research Explorer',layout='wide')
@st.cache_data
def report(name): return pd.read_csv(ROOT/name)
@st.cache_resource
def network(): return load_model()
meta=json.loads((ROOT/'metadata.json').read_text())
st.title("Alzheimer's MRI Classification | Research Explorer")
st.warning('Educational research only. Not a diagnostic tool. No patient images or medical predictions are accepted or produced.')
page=st.sidebar.radio('Explore',['Research Overview','Data Quality','Model Architecture','Training Analysis','Model Performance','Error Analysis','Explainable AI','Live CNN Demo','Responsible AI'])
if page=='Research Overview':
    for col,key,label in zip(st.columns(3),['clean_images','training_images','testing_images'],['Images','Training images','Test images']): col.metric(label,meta[key])
    st.write('Custom CNN → frozen MobileNetV2 → fine-tuned MobileNetV2 → validation macro F1 selection → reserved image-level test evaluation.')
    st.write('Research results are exported from the original notebook, not computed by the live demo.')
elif page=='Data Quality':
    st.bar_chart(report('class_distribution.csv').set_index('Class')['Images'])
    st.dataframe(report('data_quality.csv'),hide_index=True)
    st.dataframe(report('data_split_summary.csv'),hide_index=True)
    st.write('Exact duplicate checks cannot exclude related augmented images or patient overlap.')
elif page=='Model Architecture':
    st.write('The research compares a custom CNN with frozen and fine-tuned ImageNet-pretrained MobileNetV2. The selected architecture is shown below.')
    st.code((ROOT/'model_architecture.txt').read_text(),language=None)
elif page=='Training Analysis':
    name=st.selectbox('Model',['Custom CNN','Frozen MobileNetV2','Fine-tuned MobileNetV2'])
    file=dict(zip(['Custom CNN','Frozen MobileNetV2','Fine-tuned MobileNetV2'],['custom_cnn_training_history.csv','mobilenet_frozen_history.csv','mobilenet_finetuned_history.csv']))[name]
    h=report(file).set_index('Epoch')
    for cols in [['accuracy','val_accuracy'],['loss','val_loss'],['val_macro_f1']]: st.line_chart(h[cols])
elif page=='Model Performance':
    st.subheader('Validation comparison'); st.bar_chart(report('model_comparison.csv').set_index('Model')['Macro_F1'])
    st.subheader('Reserved image-level test results'); st.dataframe(report('final_evaluation.csv'),hide_index=True)
    for f in ['roc_curves.png','precision_recall_curves.png']: st.image(str(ROOT/f))
elif page=='Error Analysis':
    st.image(str(ROOT/'confusion_matrix.png')); st.dataframe(report('class_performance.csv'),hide_index=True)
    st.subheader('Recall uncertainty'); st.dataframe(report('recall_uncertainty.csv'),hide_index=True)
    st.write('Intervals describe image-level sampling uncertainty and do not account for unknown patient dependence.')
elif page=='Explainable AI':
    st.write('Grad-CAM uses gradients of a class score with respect to convolutional feature maps to produce a spatial attribution heatmap. The original notebook explores this technique. No patient heatmaps are displayed here. Attribution is not proof of clinical reasoning or causation.')
elif page=='Live CNN Demo':
    st.subheader('Nonmedical shape recognition')
    st.info('Independent PyTorch model trained only on generated geometric shapes. No connection to MRI classes or research metrics.')
    label=st.selectbox('Generate shape',LABELS); seed=int(st.number_input('Random seed',min_value=10000,max_value=1000000,value=12345,step=1))
    a=sample(label,seed); p=predict(network(),a)
    st.image(a,width=192,caption='Generated 32 × 32 grayscale shape')
    st.metric('Predicted shape',max(p,key=p.get)); st.bar_chart(pd.Series(p,name='Model score'))
    m=json.loads((ROOT/'shape_metrics.json').read_text()); st.write(f"Synthetic test accuracy: {m['test_accuracy']:.1%} on {m['test_images']} generated images. This simple benchmark does not measure medical performance.")
else:
    st.write('The research dataset matches the Alzheimer MRI Preprocessed Dataset published by Kumar and Shastri (2025) on Mendeley Data, listed under CC BY 4.0. The original collection history and underlying third-party rights remain unverified. Patient-level splitting and external clinical validation were not established. Class imbalance and possible augmented-image leakage limit interpretation. The research model is not deployed. No real image upload is offered.')
