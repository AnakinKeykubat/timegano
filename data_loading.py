"""Time-series Generative Adversarial Networks (TimeGAN) Codebase.

Reference: Jinsung Yoon, Daniel Jarrett, Mihaela van der Schaar, 
"Time-series Generative Adversarial Networks," 
Neural Information Processing Systems (NeurIPS), 2019.

Paper link: https://papers.nips.cc/paper/8789-time-series-generative-adversarial-networks

Last updated Date: April 24th 2020
Code author: Jinsung Yoon (jsyoon0823@gmail.com)

-----------------------------

data_loading.py

(0) MinMaxScaler: Min Max normalizer
(1) sine_data_generation: Generate sine dataset
(2) real_data_loading: Load and preprocess real data
  - stock_data: https://finance.yahoo.com/quote/GOOG/history?p=GOOG
  - energy_data: http://archive.ics.uci.edu/ml/datasets/Appliances+energy+prediction
"""

## Necessary Packages
import numpy as np


def MinMaxScaler(data):
  """Min Max normalizer.
  
  AÇIKLAMA: Veriyi [0,1] aralığına normalize eder. Bu, neural network eğitimi
  için kritiktir çünkü farklı feature'ların scale'leri çok farklı olabilir.
  
  Args:
    - data: original data [samples, features] - ham veri
  
  Returns:
    - norm_data: normalized data [0,1] aralığında - normalize edilmiş veri
  """
  # Her feature için minimum değeri çıkar (0'dan başlasın)
  numerator = data - np.min(data, 0)
  # Max-min farkı ile böl ([0,1] aralığına getir)
  denominator = np.max(data, 0) - np.min(data, 0)
  # 1e-7 eklenerek division by zero önlenir (constant feature'lar için)
  norm_data = numerator / (denominator + 1e-7)
  return norm_data


def sine_data_generation (no, seq_len, dim):
  """Sine data generation.
  
  AÇIKLAMA: Kontrollü deneyler için sentetik sinüs verisi üretir. Bu veri seti:
  - Ground truth temporal dynamics biliniyor
  - Farklı frekans ve fazlara sahip sinüs dalgaları
  - TimeGAN'ın temporal pattern öğrenme yeteneğini test etmek için ideal
  
  Args:
    - no: the number of samples - kaç tane time series üretilecek
    - seq_len: sequence length of the time-series - her serinin uzunluğu
    - dim: feature dimensions - kaç tane feature (farklı sinüs dalgası)
    
  Returns:
    - data: generated data [no, seq_len, dim] - üretilen sinüs verileri
  """  
  # Output listesini initialize et
  data = list()

  # Her sample için sinüs verisi üret
  for i in range(no):      
    # Her time series için temporary list
    temp = list()
    # Her feature için farklı sinüs dalgası
    for k in range(dim):
      # Her feature için rastgele frekans ve faz seç
      freq = np.random.uniform(0, 0.1)    # Düşük frekans (smooth patterns)        
      phase = np.random.uniform(0, 0.1)   # Rastgele başlangıç fazı
          
      # Seçilen frekans ve faz ile sinüs sinyali üret
      temp_data = [np.sin(freq * j + phase) for j in range(seq_len)] 
      temp.append(temp_data)
        
    # Transpose et: [dim, seq_len] → [seq_len, dim]
    temp = np.transpose(np.asarray(temp))        
    # [-1,1] aralığından [0,1] aralığına dönüştür (neural network için)
    temp = (temp + 1)*0.5
    # Listeye ekle
    data.append(temp)
                
  return data
    

def real_data_loading (data_name, seq_len):
  """Load and preprocess real-world datasets.
  
  AÇIKLAMA: Gerçek dünya zaman serisi verilerini yükler ve TimeGAN için hazırlar.
  İki veri seti desteklenir:
  - Stock: Google hisse senedi fiyatları (finansal zaman serisi)
  - Energy: Ev enerji tüketim verileri (IoT sensor verileri)
  
  Args:
    - data_name: stock or energy - hangi veri setini yükleyeceği
    - seq_len: sequence length - zaman serisi pencere uzunluğu
    
  Returns:
    - data: preprocessed data [samples, seq_len, features] - işlenmiş veri
  """  
  assert data_name in ['stock','energy']
  
  # CSV dosyasından ham veriyi yükle
  if data_name == 'stock':
    # Google hisse senedi verileri (Open, High, Low, Close, Volume, etc.)
    ori_data = np.loadtxt('data/stock_data.csv', delimiter = ",",skiprows = 1)
  elif data_name == 'energy':
    # Enerji tüketim verileri (farklı cihazların güç tüketimi)
    ori_data = np.loadtxt('data/energy_data.csv', delimiter = ",",skiprows = 1)
        
  # AÇIKLAMA: CSV'de en yeni veriler üstte olabilir, kronolojik sıraya çevir
  ori_data = ori_data[::-1]
  # [0,1] aralığına normalize et (neural network için kritik)
  ori_data = MinMaxScaler(ori_data)
    
  # Sliding window ile zaman serisi sequence'ları oluştur
  temp_data = []    
  # Her seq_len uzunluğunda bir pencere oluştur
  for i in range(0, len(ori_data) - seq_len):
    _x = ori_data[i:i + seq_len]  # [i, i+seq_len) aralığındaki veri
    temp_data.append(_x)
        
  # AÇIKLAMA: Veriyi karıştır (i.i.d assumption için)
  # Zaman serilerinde temporal order önemli ama sample'lar arası bağımsızlık istiyoruz
  idx = np.random.permutation(len(temp_data))    
  data = []
  for i in range(len(temp_data)):
    data.append(temp_data[idx[i]])
    
  return data