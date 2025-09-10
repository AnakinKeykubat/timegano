"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar, 
"Time-series Generative Adversarial Networks," 
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

Last updated Date: April 24th 2020
Code author: Jinsung Yoon (jsyoon0823@gmail.com)

-----------------------------

main_timegan.py

(1) Import data
(2) Generate synthetic data
(3) Evaluate the performances in three ways
  - Visualization (t-SNE, PCA)
  - Discriminative score
  - Predictive score
"""

## Necessary packages
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# TensorFlow 2.x compatibility
import tensorflow as tf
tf.compat.v1.disable_eager_execution()

# 1. TimeGAN model
from timegan import timegan
# 2. Data loading
from data_loading import real_data_loading, sine_data_generation
# 3. Metrics
from metrics.discriminative_metrics import discriminative_score_metrics
from metrics.predictive_metrics import predictive_score_metrics
from metrics.visualization_metrics import visualization


def main (args):
  """Main function for timeGAN experiments.
  
  AÇIKLAMA: Bu fonksiyon TimeGAN'ın tüm pipeline'ını yönetir:
  1. Veri yükleme ve ön işleme
  2. TimeGAN modeli ile sentetik veri üretme  
  3. Kapsamlı performans değerlendirmesi (3 farklı metrik)
  4. Görselleştirme (PCA, t-SNE)
  
  Args:
    - data_name: sine, stock, or energy - hangi veri setini kullanacak
    - seq_len: sequence length - zaman serisi uzunluğu
    - Network parameters (should be optimized for different datasets)
      - module: gru, lstm, or lstmLN - RNN tipi
      - hidden_dim: hidden dimensions - gizli katman boyutu
      - num_layer: number of layers - katman sayısı
      - iteration: number of training iterations - eğitim iterasyonu
      - batch_size: the number of samples in each batch - batch boyutu
    - metric_iteration: number of iterations for metric computation - metrik hesaplama tekrarı
  
  Returns:
    - ori_data: original data - orijinal veri
    - generated_data: generated synthetic data - üretilen sentetik veri
    - metric_results: discriminative and predictive scores - performans metrikleri
  """
  ## Data loading
  # ============================================================================
  # VERİ YÜKLEME VE ÖN İŞLEME
  # ============================================================================
  # AÇIKLAMA: 3 farklı veri seti desteklenir - her birinin kendine özgü özellikleri var
  
  if args.data_name in ['stock', 'energy']:
    # Gerçek dünya verileri - CSV dosyalarından yükle ve preprocess et
    ori_data = real_data_loading(args.data_name, args.seq_len)
  elif args.data_name == 'sine':
    # Sentetik sinüs verisi - kontrollü deney için ideal
    no, dim = 10000, 5  # 10K sample, 5 feature
    ori_data = sine_data_generation(no, args.seq_len, dim)
    
  print(args.data_name + ' dataset is ready.')
    
  ## Synthetic data generation by TimeGAN
  # ============================================================================
  # TIMEGAN MODELİ İLE SENTETİK VERİ ÜRETİMİ
  # ============================================================================
  # AÇIKLAMA: TimeGAN'ın 3 aşamalı eğitim sürecini çalıştır
  
  # Network parametrelerini hazırla
  parameters = dict()  
  parameters['module'] = args.module           # RNN tipi (GRU/LSTM/LSTMLN)
  parameters['hidden_dim'] = args.hidden_dim   # Gizli katman boyutu
  parameters['num_layer'] = args.num_layer     # RNN katman sayısı
  parameters['iterations'] = args.iteration    # Her aşama için iterasyon sayısı
  parameters['batch_size'] = args.batch_size   # Mini-batch boyutu
      
  # TimeGAN ana fonksiyonunu çağır - 3 aşamalı eğitim + sentetik veri üretimi
  generated_data = timegan(ori_data, parameters)   
  print('Finish Synthetic Data Generation')
  
  ## Performance metrics   
  # ============================================================================
  # PERFORMANS DEĞERLENDİRMESİ - 3 FARKLI METRİK
  # ============================================================================
  # AÇIKLAMA: TimeGAN'ın başarısını çok boyutlu olarak değerlendir
  
  # Sonuçları saklamak için dictionary
  metric_results = dict()
  
  # 1. Discriminative Score - Distributional Similarity
  # AÇIKLAMA: Post-hoc classifier gerçek/sentetik ayırt edebiliyor mu?
  # İdeal skor: 0.5'e yakın (ayırt edemez = iyi)
  discriminative_score = list()
  for _ in range(args.metric_iteration):
    temp_disc = discriminative_score_metrics(ori_data, generated_data)
    discriminative_score.append(temp_disc)
      
  metric_results['discriminative'] = np.mean(discriminative_score)
      
  # 2. Predictive Score - Temporal Consistency  
  # AÇIKLAMA: Sentetik veri ile eğitilen model gerçek veriyi tahmin edebiliyor mu?
  # Düşük MAE = temporal dynamics korunmuş
  predictive_score = list()
  for tt in range(args.metric_iteration):
    temp_pred = predictive_score_metrics(ori_data, generated_data)
    predictive_score.append(temp_pred)   
      
  metric_results['predictive'] = np.mean(predictive_score)     
          
  # 3. Visualization - Qualitative Assessment
  # AÇIKLAMA: Görsel olarak gerçek ve sentetik verinin dağılımını karşılaştır
  visualization(ori_data, generated_data, 'pca')   # Principal Component Analysis
  visualization(ori_data, generated_data, 'tsne')  # t-Distributed Stochastic Neighbor Embedding
  
  ## Print discriminative and predictive scores
  # ============================================================================
  # SONUÇLARI YAZDIRMA VE DÖNDÜRME
  # ============================================================================
  print("="*60)
  print("TIMEGAN PERFORMANS SONUÇLARI:")
  print("="*60)
  print(f"Discriminative Score: {metric_results['discriminative']:.4f}")
  print(f"Predictive Score: {metric_results['predictive']:.4f}")
  print("="*60)
  print("Not: Discriminative score 0.5'e yakın olmalı (düşük = iyi)")
  print("Not: Predictive score düşük olmalı (düşük MAE = iyi)")
  print("="*60)

  return ori_data, generated_data, metric_results


if __name__ == '__main__':  
  
  # Inputs for the main function
  parser = argparse.ArgumentParser()
  parser.add_argument(
      '--data_name',
      choices=['sine','stock','energy'],
      default='stock',
      type=str)
  parser.add_argument(
      '--seq_len',
      help='sequence length',
      default=24,
      type=int)
  parser.add_argument(
      '--module',
      choices=['gru','lstm','lstmLN'],
      default='gru',
      type=str)
  parser.add_argument(
      '--hidden_dim',
      help='hidden state dimensions (should be optimized)',
      default=24,
      type=int)
  parser.add_argument(
      '--num_layer',
      help='number of layers (should be optimized)',
      default=3,
      type=int)
  parser.add_argument(
      '--iteration',
      help='Training iterations (should be optimized)',
      default=50000,
      type=int)
  parser.add_argument(
      '--batch_size',
      help='the number of samples in mini-batch (should be optimized)',
      default=128,
      type=int)
  parser.add_argument(
      '--metric_iteration',
      help='iterations of the metric computation',
      default=10,
      type=int)
  
  args = parser.parse_args() 
  
  # Calls main function  
  ori_data, generated_data, metrics = main(args)