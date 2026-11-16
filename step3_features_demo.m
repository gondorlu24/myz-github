%% step3_features_demo.m
% Tek bir klip uzerinde projenin ana fikrini gosterir:
%   ses -> STFT -> maske -> ters STFT -> temizlenmis ses
%
% Burada maskeyi temiz sesi BILEREK hesapliyoruz ("ideal maske").
% Yani henuz ag yok; bu, agin ulasabilecegi en iyi sonucun (ust sinirin)
% ne oldugunu gosterir. step4'te ag bu maskeyi sadece gurultulu sese
% bakarak tahmin etmeyi ogrenecek.

%% Ayarlar
fs   = 16000;
nfft = 512;                       % pencere boyu: 512 ornek = 32 ms
hop  = 256;                       % kaydirma: 256 ornek = 16 ms
win  = hann(nfft, 'periodic');

clipName = 'test_00002.wav';      % test setinde 2. klip: SNR = 0 dB
cleanFile = fullfile('dataset_v2', 'test', 'clean', clipName);
noisyFile = fullfile('dataset_v2', 'test', 'noisy', clipName);

%% 1) Sesleri oku
[s, ~] = audioread(cleanFile);    % s: temiz konusma
[x, ~] = audioread(noisyFile);    % x: gurultulu konusma

%% 2) STFT: zaman sinyalini zaman-frekans matrisine cevir
% Satirlar frekans (257 tane: 0 - 8 kHz), sutunlar zaman dilimleri.
% Her eleman karmasik sayi: genligi "o an o frekansta ne kadar enerji var",
% fazi ise dalganin konumunu soyler.
% Basa ve sona yarim pencere kadar sifir ekliyoruz; boylece sesin ilk ve son
% ornekleri de iki pencere tarafindan kapsanir ve geri donusumde uclar bozulmaz.
pad = nfft - hop;
z   = zeros(pad, 1);
S = stft([z; s; z], fs, 'Window', win, 'OverlapLength', nfft-hop, ...
         'FFTLength', nfft, 'FrequencyRange', 'onesided');
X = stft([z; x; z], fs, 'Window', win, 'OverlapLength', nfft-hop, ...
         'FFTLength', nfft, 'FrequencyRange', 'onesided');
fprintf('Spektrogram boyutu: %d frekans x %d zaman dilimi\n', size(X,1), size(X,2));

%% 3) Ideal maske: her noktada "temiz genlik / gurultulu genlik"
% 1'e yakin -> o nokta neredeyse tamamen konusma, kalsin
% 0'a yakin -> o nokta neredeyse tamamen gurultu, silinsin
M = abs(S) ./ (abs(X) + eps);
M = min(M, 1);                    % 1'in ustunu kirp (ag da 0-1 arasi uretecek)

%% 4) Maskeyi uygula ve sese geri don
% Genligi maskeyle carpiyoruz, fazi gurultulu sesten aynen aliyoruz.
Y = M .* X;
y = istft(Y, fs, 'Window', win, 'OverlapLength', nfft-hop, ...
          'FFTLength', nfft, 'FrequencyRange', 'onesided');
y = real(y);
y = y(pad+1 : end-pad);          % eklenen sifirlari geri at

%% 5) Sayisal karsilastirma: SNR ne kadar iyilesti?
n = min([numel(s), numel(x), numel(y)]);
s = s(1:n);  x = x(1:n);  y = y(1:n);
snrBefore = 10*log10(sum(s.^2) / sum((x - s).^2));
snrAfter  = 10*log10(sum(s.^2) / sum((y - s).^2));
fprintf('SNR once : %5.1f dB\n', snrBefore);
fprintf('SNR sonra: %5.1f dB (ideal maske ile)\n', snrAfter);

%% 6) Gorsel karsilastirma
t = (0:size(X,2)-1) * hop / fs;
f = (0:size(X,1)-1) * fs / nfft / 1000;
toDB = @(Z) 20*log10(abs(Z) + 1e-6);
cl = [-100 0];

figure('Name', 'step3: ideal maske');
subplot(4,1,1); imagesc(t, f, toDB(S), cl); axis xy; title('Temiz'); ylabel('kHz');
subplot(4,1,2); imagesc(t, f, toDB(X), cl); axis xy; title('Gurultulu'); ylabel('kHz');
subplot(4,1,3); imagesc(t, f, M, [0 1]);    axis xy; title('Maske (0 = sil, 1 = kalsin)'); ylabel('kHz');
subplot(4,1,4); imagesc(t, f, toDB(Y), cl); axis xy; title('Maskelenmis cikti'); ylabel('kHz');
xlabel('Zaman (s)');

%% 7) Dinle: gurultulu -> maskelenmis -> temiz
% Asagidaki satiri Command Window'a yapistir:
%   sound(x, fs); pause(4.5); sound(y, fs); pause(4.5); sound(s, fs);
