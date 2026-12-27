# Derin Öğrenme ile Konuşmada Arka Plan Gürültüsü Bastırma

Machine Learning for Electronic Engineering Students dersi grup projesi (4 kişi).
MathWorks Excellence in Innovation, proje no. 193.

Amaç: gürültülü konuşma kaydından arka plan gürültüsünü bastıran bir derin öğrenme ağını
MATLAB'da tasarlamak, Microsoft DNS-Challenge verisiyle eğitmek ve hem objektif metriklerle
hem dinleme testiyle değerlendirmek.

## Durum (27 Aralık 2026)

| README adımı (MathWorks 193) | Durum |
|---|---|
| 1. Literatür taraması | Yapılacak |
| 2. DNS verisi | Tamam |
| 3. Ağ tasarımı (CNN + RNN) | Tamam |
| 4. Eğitim | Tamam, ana model M5 sabitlendi |
| 5. Objektif değerlendirme | Tamam |
| 5. Dinleyerek değerlendirme | Test yayında, cevaplar bekleniyor |
| İleri seviye 1: gerçek zamanlı çalışma | Tamam, ölçüm ve canlı demo |
| Ek deney: arka plandaki konuşmacıyı bastırma (M6) | Tamam |

Kısaca: ana model test setinde SI-SDR'ı 9,3 dB, algılanan kaliteyi (ViSQOL) 0,78 puan artırıyor ve
tek işlemci çekirdeğinde sürenin yaklaşık %4'ünü kullanarak gerçek zamanlı çalışıyor.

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
| `step6_realtime.m` | Modeli sesi parça parça vererek çalıştırır, işlem süresini ölçer |
| `step7_clean_subset.m` | Sonuçları, gürültü kaydı eğitimde geçmeyen test kliplerinde yeniden hesaplar |
| `step8_listening_clips.m` | Dinleme testindeki kliplerin model çıktısını üretir |
| `step9_live_demo.m` | Canlı demo: mikrofonu gerçek zamanlı temizler, kaydeder |
| `step10_download_rir.m` | Oda dürtü yanıtlarını indirir (bırakılan yankı giderme deneyi) |
| `step12_two_talkers.m` | Arka plan başka bir konuşmayken modelleri ölçer |
| `step13_train_talker.m` | M5'ten ince ayarla M6'yı eğitir |
| `listen_clip.m` | Bir klibi gürültülü, model çıktısı ve temiz haliyle çalar |
| `nsFeatures.m`, `nsISTFT.m` | Özellik çıkarma ve sese geri dönüş |
| `nsPredictMask.m` | Bir modelin maskesini hesaplar |
| `nsFastNet.m`, `nsFastStep.m` | Ağı `predict` olmadan, dilim dilim ve hızlı çalıştırır (step6, step9) |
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

Üç kümenin konuşmacıları ve gürültü dosyaları ayrıdır, ancak aynı gürültü kaydının farklı parçaları
birden çok kümeye düşebilir (bkz. Sonuçlar).
Kaynak: DNS-Challenge 4 arşivleri (VCTK temiz konuşma, Freesound gürültüleri).

Kendiniz üretmek isterseniz sırayla: `step1_download.m`, `step1b_download_more.m`,
`step2_make_dataset.m`. Yaklaşık 40 GB boş disk alanı gerekir.

### Ek paketler

- `Mert_Extra.zip`: ana model dışındaki eğitilmiş modeller, ölçüm sonuçları, eğitim grafikleri, ses
  örnekleri. İçeriği kendi `README.md` dosyasında.
- `dataset_v2.zip`: veri seti. Her kümenin `metadata.csv` dosyası klibin SNR'ını, konuşmasını ve gürültüsünü yazar.

## Hızlı başlangıç (eğitim yapmadan)

1. Drive'dan `dataset_v2` klasörünü ve `v2_crn512_sa_full.mat` dosyasını indirin.
2. `listen_clip.m` içinde klip adını seçip çalıştırın.
3. `step5_full_eval.m` ile modelleri ölçün (`models` listesini ve `splitName` ayarını düzenleyin).

## Sonuçlar (test seti)

Ana sonuçlar, 1200 test klibinin **gürültü kaydı v2 eğitim setinde hiç geçmeyen 412'si** üzerinden
verilir (209 ayrı gürültü kaydı, 8 konuşmacı). Sebebi: DNS gürültü dosyaları uzun kayıtların numaralı
parçalarıdır ve `step2` dosya bazında ayırdığı için 788 test klibinde gürültü, eğitimde de geçen bir
kaydın başka bir parçasıdır. Test konuşmacılarının hiçbiri v2 eğitiminde yoktur.
Hesap: `step7_clean_subset.m`.

| Model | Dosya | Bir öncekinden farkı | Eğitim süresi |
|---|---|---|---|
| M1 | `model_gru.mat` | Başlangıç: 2 GRU x 256 hücre, kayıp = maske farkı, 6000 klip / 20 konuşmacı | 3 dk |
| M2 | `model_gru_sa.mat` | Kayıp = uygulanmış maske (signal approximation) | 5 dk |
| M3 | `model_gru512_sa.mat` | 512 hücre ve daha uzun eğitim (en fazla 60 tur, önceki 30) | 24 dk |
| M4 | `v2_gru512_sa.mat` | 20000 klip / 76 konuşmacı | 103 dk |
| M5 | `v2_crn512_sa_full.mat` | GRU'dan önce 3 evrişim katmanı (ana model) | 204 dk |

Eğitim süreleri GTX 1070 Ti içindir.

Temiz 412 klip:

| Sistem | Genlik SNR (dB) | SI-SDR (dB) | STOI | ViSQOL (1-5) | Çıkış SIR (dB) | Gürültü azaltma (dB) | Konuşma kaybı (dB) |
|---|---|---|---|---|---|---|---|
| Gürültülü (işlem yok) | 7,54 | 7,04 | 0,76 | 3,35 | 6,87 | 0,00 | 0,00 |
| M1* | 12,55 | 12,16 | 0,79 | 3,73 | 13,78 | 8,15 | 1,23 |
| M2* | 16,32 | 15,17 | 0,81 | 4,01 | 17,73 | 11,50 | 0,63 |
| M3* | 16,98 | 15,71 | 0,82 | 4,06 | 18,21 | 11,90 | 0,56 |
| M4 | 17,12 | 15,87 | 0,82 | 4,08 | 18,42 | 12,13 | 0,58 |
| **M5** | **17,76** | **16,35** | **0,83** | **4,13** | **18,65** | **12,28** | **0,50** |
| İdeal maske (üst sınır) | 28,00 | 20,46 | 0,96 | 4,86 | 19,62 | 12,91 | 0,15 |

\* M1-M3 eski veri setiyle eğitildi; test kliplerinin bir kısmında o eğitimle ortak konuşmacı ya da
gürültü kaydı vardır, yani biraz iyi görünebilirler. Beş modelin de hiç duymadığı 96 klipte sıralama
aynıdır (SI-SDR: 12,88 / 15,54 / 15,97 / 16,36 / 16,69 dB).

M5'in gürültülü sese göre iyileşmesi, %95 güven aralığıyla (aynı gürültü kaydından gelen klipler
birlikte örneklenmiştir): SI-SDR +9,31 dB [8,75; 9,91], STOI +0,07 [0,06; 0,08],
ViSQOL +0,78 [0,72; 0,85].

Ana modelin (M5) giriş SNR seviyesine göre sonuçları (temiz klipler):

| Giriş SNR | Klip | SI-SDR: gürültülü → M5 | ViSQOL: gürültülü → M5 | STOI: gürültülü → M5 |
|---|---|---|---|---|
| -5 dB | 75 | -5,00 → 9,32 | 2,45 → 3,78 | 0,64 → 0,75 |
| 0 dB | 75 | 0,00 → 11,87 | 2,96 → 3,99 | 0,69 → 0,79 |
| 5 dB | 72 | 5,00 → 15,76 | 3,17 → 4,05 | 0,76 → 0,83 |
| 10 dB | 62 | 10,00 → 18,60 | 3,56 → 4,18 | 0,77 → 0,84 |
| 15 dB | 53 | 15,00 → 20,87 | 3,87 → 4,37 | 0,84 → 0,89 |
| 20 dB | 75 | 20,00 → 23,39 | 4,26 → 4,51 | 0,87 → 0,90 |

Ölçüler: SI-SDR dalga biçimi benzerliği; STOI anlaşılırlık; ViSQOL algılanan kalite
(MATLAB Audio Toolbox'ta PESQ bulunmadığı için onun yerine kullanıldı); SIR çıkışta
konuşmanın gürültüye oranı.

Çıkarımlar:

- Ana model gürültüyü ortalama 12,3 dB azaltır, karşılığında konuşmadan 0,50 dB kaybeder. Hiçbir SNR
  seviyesinde ortalama olarak gürültülü sesten kötü değildir.
- En büyük katkı kayıp fonksiyonundan geldi (M1 → M2: SI-SDR +3,0 dB, ViSQOL +0,28). Maskenin
  kendisini değil, maske uygulandıktan sonraki spektrogramı temiz spektrograma yaklaştırmak güçlü
  konuşma kutucuklarını korur.
- Ağı büyütüp daha uzun eğitmek +0,5 dB, veriyi artırmak +0,2 dB, evrişim eklemek +0,5 dB kazandırdı.
- Anlaşılırlıkta üst sınıra mesafe büyüktür (STOI 0,83; ideal maske 0,96).

Gerçek zamanlı çalışma (`step6_realtime.m`): ses 16 ms'lik parçalar halinde, tek işlemci çekirdeğinde,
ekran kartı olmadan işlendi (4,35 milyon ağırlık, 2460 parça).

| Yöntem | Ortalama | %99'luk | En uzun | 16 ms'yi aşan parça |
|---|---|---|---|---|
| MATLAB `predict` ile | 12,27 ms | 18,51 ms | 44,90 ms | 45 |
| Aynı ağ, doğrudan matris çarpımıyla | 0,65 ms | 0,84 ms | 1,79 ms | 0 |

İkinci yöntem bütçenin yaklaşık %4'ünü kullanır (RTF 0,04). Parça parça işleme, klibi tek seferde
işlemekle aynı sonucu verir (en düşük uyum 126 dB).

### Canlı demo ve gerçek kayıt

`step9_live_demo.m` mikrofondan gelen sesi 16 ms'lik parçalar halinde işleyip kulaklığa verir.
Model boşluk tuşuyla açılıp kapatılır, girdi ve çıktı `kayitlar` klasörüne yazılır.

Sıradan bir USB kulaklıkla (GamePower Medusa 7.1) yapılan 22 saniyelik denemede parça başına hesap
ortalama 1,40 ms, en fazla 5,87 ms sürdü (bütçe 16 ms) ve hiç ses kaybı olmadı. Konuşma Türkçeydi;
model yalnızca İngilizce konuşma ve bilgisayarda karıştırılmış gürültüyle eğitilmişti.

![Canlı kayıt: mikrofon girişi ve model çıkışı](sekiller/canli_kayit_spektrogram.png)

| Bölüm | Konuşma dışı anlarda azalma | Konuşma sırasında toplam seviye değişimi |
|---|---|---|
| Gürültüsüz (mikrofon hışırtısı) | 19 dB | -0,8 dB |
| Yağmur (telefondan) | 26 dB | -1,2 dB |
| Yağmur + klavye | 22 dB | -1,9 dB |
| Klavye | 19 dB | -0,6 dB |

Bu tek konuşmacılı tek bir kayıttır; genel bir kanıt değil, örnek olarak okunmalıdır. Konuşmayla aynı
anda gelen yağmurdan hafif bir iz kalmaktadır.

Demoyu kullanırken: kulaklık takın ve Windows'ta mikrofonun **Audio enhancements** ayarını **Off**
yapın. Açıkken gürültüyü modelden önce Windows bastırıyor ve deneme geçersiz oluyor.

### Dinleme testi

Kör test: 8 sahne, her birinin gürültülü, modelden geçmiş ve temiz hali (24 klip), herkeste farklı
sırada. Klipler gürültü kaydı eğitimde geçmeyen 412 test klibinden rastgele seçildi (-5, 0, 5 ve
10 dB'den ikişer). Dinleyen her klipte konuşmanın doğallığını, gürültünün rahatsız ediciliğini ve genel
kaliteyi 1-5 arası puanlar. Hedef en az 10 kişi.

Sonuçlar görülmeden belirlenen eleme kuralı: kulaklık takmayanlar ve temiz kliplere genel kalitede
ortalama 3,5'in altında puan verenler ana sonuca katılmaz. Projede çalışanlar teste katılmaz.

### Arka plandaki konuşmacı (M6)

M5 gürültüyü bastırır ama arka plandaki başka bir konuşmaya neredeyse dokunmaz. M6, M5'in
ağırlıklarından başlanarak ince ayarla (fine-tuning) elde edildi: eğitim kliplerinin yarısına ana
konuşmacıdan 5-20 dB daha kısık 1-3 başka konuşmacı eklendi, hedef yalnızca ana konuşmacıydı (74 dk).
Test: eğitimde olmayan konuşmacılardan 100 karışım.

| Arka plan | Seviye farkı | Arka plan azalması: M5 / M6 | Ana ses kaybı: M5 / M6 | Çıkış SI-SDR: M5 / M6 |
|---|---|---|---|---|
| Konuşma | 0 dB | 0,5 / 2,3 dB | 0,5 / 2,2 dB | -0,2 / -0,9 dB |
| Konuşma | 5 dB | 0,6 / 4,1 dB | 0,4 / 1,0 dB | 4,9 / 7,2 dB |
| Konuşma | 10 dB | 0,7 / 4,8 dB | 0,3 / 0,5 dB | 9,9 / 13,1 dB |
| Konuşma | 20 dB | 0,7 / 3,9 dB | 0,2 / 0,2 dB | 18,9 / 21,4 dB |
| Gürültü | 10 dB | 10,4 / 10,2 dB | 0,3 / 0,4 dB | 17,7 / 17,5 dB |

M6 ana konuşmacıyı seviyesinden seçmeyi öğrendi ve gürültü başarısını korudu. Ancak eğitimden önce
konan hedefe (10 dB'de en az 6 dB azalma) ulaşmadı; iki ses eşit seviyedeyse ayıramıyor. Tam ayrım için
konuşmacıya özel bilgi gerekebilir. Ana model M5'tir.

### İleriye bakış deneyi

(Doğrulama seti, 300 klip, 256 hücreli evrişimli model, hızlı eğitim):
16 ms ve 32 ms ileriye bakış SI-SDR'ı 15,50'den sırasıyla 15,75 ve 15,59'a çıkardı.
Anlamlı kazanç olmadığı için ana model geleceğe bakmayacak şekilde bırakıldı.

Dinleme gözlemleri: gürültü konuşmanın aralarına düştüğünde model çok başarılı; gürültü
konuşmayla aynı anda olduğunda konuşma net kalıyor ama gürültü arka planda duyulmaya devam
ediyor.

## Bilinen sınırlamalar

- Yalnızca genlik maskelenir, faz gürültülü sesten alınır.
- Karışık kutucuklarda maske konuşmayı ve gürültüyü birlikte kısar; konuşmayla aynı anda
  gelen gürültü tam temizlenemez.
- Gürültü başka bir konuşmaysa M5 onu bastırmaz; M6 kısmen bastırır.
- Sistem 32 ms'lik pencereyle çalışır; geleceğe bakmaz ama pencere uzunluğu kadar doğal
  gecikmesi vardır.
- Test seti 8 konuşmacıdan oluşur.
- `step4_train.m` tam ayarda bütün veriyi belleğe yükler (yaklaşık 15-20 GB RAM).
  Eğitilmiş modeli çalıştırmak ve ölçmek için birkaç GB yeterlidir.

## Yapılacaklar

- [x] Objektif değerlendirme: SI-SDR, STOI, ViSQOL, SIR
- [x] Gerçek zamanlı çalışma ölçümü ve canlı demo
- [x] Gerçek mikrofon kaydıyla deneme
- [x] Dinleme testinin hazırlanması
- [ ] Dinleme testi cevaplarının toplanması ve analizi
- [x] Arka plandaki konuşmacı deneyi (M6)
- [ ] Klasik yöntemle karşılaştırma (Wiener) ve ortak test setinde DTLN karşılaştırması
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
