# Derin Öğrenme ile Konuşmada Arka Plan Gürültüsü Bastırma

Machine Learning for Electronic Engineering Students dersi grup projesi (4 kişi).
MathWorks Excellence in Innovation, proje no. 193.

Amaç: gürültülü konuşma kaydından arka plan gürültüsünü bastıran bir derin öğrenme ağını
MATLAB'da tasarlamak, Microsoft DNS-Challenge verisiyle eğitmek ve hem objektif metriklerle
hem dinleme testiyle değerlendirmek.

## Yöntem

1. Temiz konuşma ve gürültü kayıtları bilgisayarda toplanarak gürültülü/temiz çiftler üretilir.
2. Ses, STFT ile zaman-frekans tablosuna çevrilir (16 kHz, 512 örneklik pencere, 256 kaydırma;
   4 saniyelik klip için 257 frekans x 251 zaman dilimi).
3. Ağ, gürültülü spektrogramdan her kutucuk için 0-1 arası bir maske tahmin eder.
4. Maske gürültülü spektrogramla çarpılır; faz gürültülü sesten alınır; ters STFT ile
   temizlenmiş ses elde edilir.

Ana model (CRN): frekans ekseni boyunca üç evrişim (CNN) katmanı, tam bağlantılı katman,
iki GRU (RNN) katmanı, tam bağlantılı çıkış + sigmoid. Evrişimler yalnızca frekans yönünde
kayar ve GRU tek yönlüdür; ağ geleceğe bakmaz, gerçek zamanlı çalışmaya uygundur.

## Gerekenler

- MATLAB (R2026a ile denendi)
- Signal Processing Toolbox, Audio Toolbox, Deep Learning Toolbox
- Eğitim için: NVIDIA ekran kartı + Parallel Computing Toolbox
  (Mac'lerde MATLAB GPU kullanamaz; eğitim NVIDIA kartlı PC'de yapılır.
  Eğitilmiş modeli çalıştırmak ve dinlemek her bilgisayarda mümkündür.)

## Dosyalar

| Dosya | İş |
|---|---|
| `step1_download.m` | DNS verisinden ilk alt kümeyi indirir (VCTK 1. parça + Freesound gürültüleri) |
| `step1b_download_more.m` | Daha fazla konuşmacı için VCTK'nın kalan parçalarını indirir |
| `step2_make_dataset.m` | 16 kHz, 4 sn'lik gürültülü/temiz çiftleri üretir (`dataset_v2`) |
| `step3_features_demo.m` | Tek klipte STFT, ideal maske ve geri dönüşümü gösterir (öğretici) |
| `step4_train.m` | Ağı kurar ve eğitir (kayıp, evrişim, hücre sayısı, ileriye bakış ayarlanabilir) |
| `step5_full_eval.m` | Birden çok modeli aynı kliplerde yedi ölçüyle karşılaştırır |
| `step5_quick_eval.m` | Tek modeli hızlıca (yalnızca genlik SNR) ölçer |
| `listen_clip.m` | Bir klibi gürültülü, model çıktısı ve temiz haliyle çalar |
| `nsFeatures.m`, `nsISTFT.m` | Özellik çıkarma ve sese geri dönüş |
| `nsPredictMask.m` | Bir modelin maskesini hesaplar |
| `nsToFreqImage.m` | Evrişim katmanı için biçim dönüştürücü (model dosyaları bunu kullanır) |

## Veri ve modeller (GitHub'da değil)

Veri ve model dosyaları büyük olduğu için grubun ortak Drive klasöründe durur.
`dataset_v2` klasörünü ve `.mat` model dosyalarını oradan indirip `.m` dosyalarıyla aynı
klasöre koyun.

Veri seti (`dataset_v2`):

| Küme | Klip | Konuşmacı | Gürültü dosyası | SNR |
|---|---|---|---|---|
| Eğitim | 20000 | 76 | 6102 | -5 ile 20 dB arası rastgele |
| Doğrulama | 1000 | 7 | 555 | -5 ile 20 dB arası rastgele |
| Test | 1200 | 8 | 618 | -5, 0, 5, 10, 15, 20 dB (her biri 200 klip) |

Üç kümenin konuşmacıları ve gürültü dosyaları birbirinden ayrıdır.
Kaynak: DNS-Challenge 4 arşivleri (VCTK temiz konuşma, Freesound gürültüleri).

Kendiniz üretmek isterseniz sırayla: `step1_download.m`, `step1b_download_more.m`,
`step2_make_dataset.m`. Yaklaşık 40 GB boş disk alanı gerekir.

## Hızlı başlangıç (eğitim yapmadan)

1. Drive'dan `dataset_v2` klasörünü ve `v2_crn512_sa_full.mat` dosyasını indirin.
2. `listen_clip.m` içinde klip adını seçip çalıştırın.
3. `step5_full_eval.m` ile modelleri ölçün (`models` listesini ve `splitName` ayarını düzenleyin).

## Sonuçlar (test seti)

1200 test klibi, 8 konuşmacı, eğitimde hiç kullanılmamış konuşmacı ve gürültüler.
Her satırda bir öncekine göre tek şey değişmektedir.

| Model | Dosya | Değişen şey | Eğitim süresi |
|---|---|---|---|
| M1 | `model_gru.mat` | Başlangıç: 2 GRU x 256 hücre, kayıp = maske farkı, 6000 klip / 20 konuşmacı | 3 dk |
| M2 | `model_gru_sa.mat` | Kayıp = uygulanmış maske (signal approximation) | 5 dk |
| M3 | `model_gru512_sa.mat` | 512 hücre | 24 dk |
| M4 | `v2_gru512_sa.mat` | 20000 klip / 76 konuşmacı | 103 dk |
| M5 | `v2_crn512_sa_full.mat` | GRU'dan önce 3 evrişim katmanı (ana model) | 204 dk |

Eğitim süreleri GTX 1070 Ti içindir.

Genel kalite:

| Sistem | Genlik SNR (dB) | SI-SDR (dB) | STOI | ViSQOL (MOS, 1-5) |
|---|---|---|---|---|
| Gürültülü (işlem yok) | 8,08 | 7,50 | 0,77 | 3,23 |
| M1 | 12,51 | 12,16 | 0,80 | 3,66 |
| M2 | 16,16 | 14,96 | 0,81 | 3,97 |
| M3 | 16,82 | 15,48 | 0,82 | 4,02 |
| M4 | 16,98 | 15,66 | 0,82 | 4,04 |
| **M5** | **17,61** | **16,15** | **0,82** | **4,08** |
| İdeal maske (üst sınır) | 27,45 | 20,15 | 0,95 | 4,84 |

Maskenin konuşmaya ve gürültüye etkisi:

| Sistem | Çıkış SIR (dB) | Gürültü azaltma (dB) | Konuşma kaybı (dB) |
|---|---|---|---|
| Gürültülü (işlem yok) | 7,32 | 0,00 | 0,00 |
| M1 | 13,87 | 7,95 | 1,40 |
| M2 | 17,42 | 10,79 | 0,69 |
| M3 | 17,83 | 11,12 | 0,61 |
| M4 | 18,07 | 11,37 | 0,62 |
| **M5** | **18,38** | **11,61** | **0,55** |
| İdeal maske (üst sınır) | 19,25 | 12,10 | 0,17 |

Ana modelin (M5) giriş SNR seviyesine göre sonuçları (her seviye 200 klip):

| Giriş SNR | SI-SDR: gürültülü → M5 | ViSQOL: gürültülü → M5 | STOI: gürültülü → M5 |
|---|---|---|---|
| -5 dB | -4,99 → 8,92 | 2,23 → 3,59 | 0,65 → 0,74 |
| 0 dB | 0,00 → 11,89 | 2,81 → 3,88 | 0,70 → 0,78 |
| 5 dB | 5,00 → 14,84 | 2,99 → 3,98 | 0,74 → 0,80 |
| 10 dB | 10,00 → 17,62 | 3,43 → 4,17 | 0,80 → 0,85 |
| 15 dB | 15,00 → 20,37 | 3,80 → 4,37 | 0,84 → 0,88 |
| 20 dB | 20,00 → 23,23 | 4,14 → 4,51 | 0,87 → 0,90 |

Ölçüler: SI-SDR dalga biçimi benzerliği; STOI anlaşılırlık; ViSQOL algılanan kalite
(MATLAB Audio Toolbox'ta PESQ bulunmadığı için onun yerine kullanıldı); SIR çıkışta
konuşmanın gürültüye oranı.

Çıkarımlar:

- Ana model gürültüyü ortalama 11,6 dB azaltır, bunun karşılığında konuşmadan 0,55 dB
  kaybeder. SI-SDR'ı 8,7 dB, algılanan kaliteyi 0,85 MOS puanı artırır. Hiçbir SNR
  seviyesinde gürültülü sesten kötü değildir.
- En büyük katkı kayıp fonksiyonundan geldi (M1 → M2: SI-SDR +2,8 dB, ViSQOL +0,31,
  konuşma kaybı 1,40 → 0,69 dB). Maskenin kendisini değil, maske uygulandıktan sonraki
  spektrogramı temiz spektrograma yaklaştırmak güçlü konuşma kutucuklarını korur.
- Ağı büyütmek (+0,5 dB), veriyi artırmak (+0,2 dB) ve evrişim eklemek (+0,5 dB) küçük ama
  tutarlı kazançlar sağladı.
- Anlaşılırlık (STOI) en az iyileşen ölçüdür (0,77 → 0,82; ideal maske 0,95).
- Gürültü azaltma miktarı ideal maskeye yakındır (11,6'ya karşı 12,1 dB); kalan fark,
  hangi kutucukların kısılacağındaki incelikten gelir.

İleriye bakış deneyi (doğrulama seti, 300 klip, 256 hücreli evrişimli model, hızlı eğitim):
16 ms ve 32 ms ileriye bakış SI-SDR'ı 15,50'den sırasıyla 15,75 ve 15,59'a çıkardı.
Anlamlı kazanç olmadığı için ana model geleceğe bakmayacak şekilde bırakıldı.

Not: M1-M3 eski veri setiyle eğitildi; eğitim konuşmacılarından bazıları test setinde
bulunabilir. Bu, o modelleri olduklarından biraz iyi gösterebilir.

Dinleme gözlemleri: gürültü konuşmanın aralarına düştüğünde model çok başarılı; gürültü
konuşmayla aynı anda olduğunda konuşma net kalıyor ama gürültü arka planda duyulmaya devam
ediyor.

## Bilinen sınırlamalar

- Yalnızca genlik maskelenir, faz gürültülü sesten alınır.
- Karışık kutucuklarda maske konuşmayı ve gürültüyü birlikte kısar; konuşmayla aynı anda
  gelen gürültü tam temizlenemez.
- Gürültü başka bir konuşmaysa model onu ayırt edemez.
- Sistem 32 ms'lik pencereyle çalışır; geleceğe bakmaz ama pencere uzunluğu kadar doğal
  gecikmesi vardır.
- Test seti 8 konuşmacıdan oluşur.
- `step4_train.m` tam ayarda bütün veriyi belleğe yükler (yaklaşık 15-20 GB RAM).
  Eğitilmiş modeli çalıştırmak ve ölçmek için birkaç GB yeterlidir.

## Yapılacaklar

- [x] Objektif değerlendirme: SI-SDR, STOI, ViSQOL, SIR
- [ ] Grupla dinleme testi (sübjektif değerlendirme)
- [ ] MathWorks örneğindeki basit ağı referans model olarak eğitmek
- [ ] Gerçek zamanlı çalışma ölçümü (kare başına işlem süresi)
- [ ] Literatür özeti
- [ ] Rapor ve sunum

## İş bölümü

| Rol | İş | Kişi |
|---|---|---|
| Veri ve eğitim | `step1`-`step4`, GPU'lu makinede eğitim | Mert |
| Literatür | Kaynak makalelerin özeti, raporun giriş bölümü | |
| Değerlendirme | Metrikler, tablolar, dinleme testi | |
| Rapor ve sunum | Metnin birleştirilmesi, şekiller, slaytlar | |

## Kaynaklar

- Proje tanımı: MathWorks Excellence in Innovation, proje 193
- Veri: https://github.com/microsoft/DNS-Challenge
- Referans örnek: MathWorks, "Denoise Speech Using Deep Learning Networks"
