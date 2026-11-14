# Derin Öğrenme ile Konuşmada Arka Plan Gürültüsü Bastırma

Machine Learning for Electronic Engineering Students dersi grup projesi.
MathWorks Excellence in Innovation, proje no. 193.

Amaç: gürültülü konuşma kaydından arka plan gürültüsünü bastıran bir derin öğrenme ağını
MATLAB'da tasarlamak, Microsoft DNS-Challenge verisiyle eğitmek ve hem objektif metriklerle
hem dinleme testiyle değerlendirmek.

## Yöntem (özet)

1. Temiz konuşma ve gürültü kayıtları bilgisayarda toplanarak gürültülü/temiz çiftler üretilir.
2. Ses, STFT ile zaman-frekans gösterimine (spektrogram) çevrilir.
3. Ağ, gürültülü spektrogramdan her zaman-frekans noktası için 0-1 arası bir maske tahmin eder.
4. Maske gürültülü spektrogramla çarpılır, ters STFT ile temizlenmiş ses elde edilir.
5. Çıktı, temiz orijinalle karşılaştırılarak değerlendirilir.

## Gerekenler

- MATLAB (R2020b veya sonrası)
- Signal Processing Toolbox, Audio Toolbox, Deep Learning Toolbox
- Eğitim için: NVIDIA ekran kartı + Parallel Computing Toolbox
  (Mac'lerde MATLAB GPU kullanamaz; eğitim NVIDIA kartlı PC'de yapılır)

## Dosyalar

| Dosya | İş | Durum |
|---|---|---|
| `step1_download.m` | DNS verisinden küçük bir alt kümeyi indirir ve açar | Hazır |
| `step2_make_dataset.m` | 16 kHz, 4 sn'lik gürültülü/temiz çiftleri üretir | Hazır |
| `step3_...` | Özellik çıkarma (STFT, maske) | Yapılacak |
| `step4_...` | Ağların kurulması ve eğitimi | Yapılacak |
| `step5_...` | Değerlendirme (metrikler, dinleme testi) | Yapılacak |

## Veri

Veri GitHub'da tutulmaz (çok büyük). İki seçenek:

- **Önerilen:** Hazır `dataset` klasörünü grubun ortak Drive klasöründen indirip
  proje klasörünün içine koyun. Herkes aynı veriyle çalışmış olur.
- **Kendiniz üretmek için:** önce `step1_download.m`, sonra `step2_make_dataset.m` çalıştırın.

Veri seti ayarları: 6000 eğitim, 500 doğrulama, 600 test klibi; eğitimde SNR -5 ile 20 dB
arası rastgele, testte sabit altı seviye (-5, 0, 5, 10, 15, 20 dB). Test setindeki
konuşmacılar ve gürültü dosyaları eğitimde kullanılmaz.

## İş bölümü

| Rol | İş | Kişi |
|---|---|---|
| Veri ve eğitim | `step1`-`step4`, GPU'lu makinede eğitim | Mert |
| Literatür | Kaynak makalelerin özeti, raporun giriş bölümü | |
| Değerlendirme | `step5`, metrik tabloları, dinleme testi | |
| Rapor ve sunum | Metnin birleştirilmesi, şekiller, slaytlar | |

## Takvim

| Hafta | İş |
|---|---|
| 1 | Veri hazırlığı, literatür özeti |
| 2 | Referans model ve GRU maske modeli, ilk eğitimler |
| 3 | Değerlendirme, dinleme testi, gerçek zamanlılık ölçümü |
| 4 | Rapor ve sunum |

## Kaynaklar

- Proje tanımı: MathWorks Excellence in Innovation, proje 193
- Veri: https://github.com/microsoft/DNS-Challenge
- Referans örnek: MathWorks, "Denoise Speech Using Deep Learning Networks"
