%% step13_train_talker.m
% M5'i, arka plandaki baska konusmacilari da bastiracak sekilde egitmeye
% devam eder (M6). M5 dosyasi degismez.
%
% Egitim kliplerinin yarisi oldugu gibi kullanilir (konusma + gurultu), boylece
% ag bildigini unutmaz. Diger yarisina ana konusmacidan daha kisik 1-3 baska
% konusmaci eklenir. Hedef her zaman yalnizca ana konusmacidir; ag hangi sesin
% ana ses oldugunu seviyesinden anlamayi ogrenir.
%
% Konusmaci ayrimi dataset_v2 ile aynidir: arka plan konusmacilari da ayni
% kumeden secilir, test konusmacilari egitimde kullanilmaz.
%
% Gerekli dosyalar: nsToFreqImage.m, dataset_v2, model dosyasi
% quickTest = true: birkac dakikalik calisma kontrolu.  false: asil egitim.

quickTest  = false;

baseModel  = 'v2_crn512_sa_full.mat';
outModel   = 'v2_crn512_talker.mat';
dataRoot   = 'dataset_v2';
sirAralik  = [5 20];                   % ana konusmaci arka plandan kac dB guclu
pKonusmaci = 0.5;                      % arka plan konusmacisi eklenen klip orani
pGurultu   = 0.5;                      % bu kliplerin kacinda gurultu de kalsin

if quickTest
    nTrain = 300;    nVal = 50;    maxEpochs = 1;
else
    nTrain = 20000;  nVal = 1000;  maxEpochs = 24;
end
rng(3);

%% 1) Model ve veri
base = load(baseModel);
fprintf('Egitim verisi hazirlaniyor...\n');
[XTrain, TTrain] = hazirla(dataRoot, 'train', nTrain, base, sirAralik, pKonusmaci, pGurultu);
fprintf('Dogrulama verisi hazirlaniyor...\n');
[XVal, TVal] = hazirla(dataRoot, 'val', nVal, base, sirAralik, pKonusmaci, pGurultu);

%% 2) M5'in agirliklarindan devam et
miniBatch = 32;
options = trainingOptions("adam", ...
    MaxEpochs            = maxEpochs, ...
    MiniBatchSize        = miniBatch, ...
    InitialLearnRate     = 3e-4, ...
    LearnRateSchedule    = "piecewise", ...
    LearnRateDropPeriod  = 8, ...
    LearnRateDropFactor  = 0.5, ...
    GradientThreshold    = 5, ...
    Shuffle              = "every-epoch", ...
    ValidationData       = {XVal, TVal}, ...
    ValidationFrequency  = floor(numel(XTrain) / miniBatch), ...
    ValidationPatience   = 6, ...
    OutputNetwork        = "best-validation", ...
    ExecutionEnvironment = "auto", ...
    Plots                = "training-progress", ...
    Verbose              = true);

tic;
[net, info] = trainnet(XTrain, TTrain, base.net, @saLoss, options);
trainMinutes = toc / 60;
fprintf('Egitim suresi: %.1f dakika\n', trainMinutes);

%% 3) Kaydet (normalizasyon M5 ile ayni kalir)
mu = base.mu;  sigma = base.sigma;  maskPower = base.maskPower;
lossType = "sa";  lookahead = 0;
if quickTest, outModel = strrep(outModel, '.mat', '_quicktest.mat'); end
save(outModel, 'net', 'mu', 'sigma', 'info', 'trainMinutes', 'maskPower', 'lossType', 'lookahead');
fprintf('Model kaydedildi: %s\n', outModel);
clear XTrain TTrain XVal TVal

%% Yardimci fonksiyonlar
function [F, T] = hazirla(kok, sp, nMax, base, sirAralik, pKonusmaci, pGurultu)
    M    = readtable(fullfile(kok, sp, 'metadata.csv'), 'TextType', 'string', 'Delimiter', ',');
    kisi = regexprep(M.clean_source, '^.*[\\/]([^\\/]+)[\\/][^\\/]+$', '$1');
    n    = min(nMax, height(M));
    F = cell(n, 1);  T = cell(n, 1);
    for i = 1:n
        s = audioread(fullfile(kok, sp, 'clean', M.file(i)));
        x = audioread(fullfile(kok, sp, 'noisy', M.file(i)));
        if rand < pKonusmaci
            baskalari = find(kisi ~= kisi(i));
            b = zeros(size(s));
            for q = 1:randi(3)
                j = baskalari(randi(numel(baskalari)));
                k = audioread(fullfile(kok, sp, 'clean', M.file(j)));
                b = b + circshift(k / (rms(k) + eps), randi(numel(k)));
            end
            v = (x - s) * (rand < pGurultu);
            [x, s] = karistir(s, b, v, sirAralik(1) + rand * diff(sirAralik));
        end
        X  = tablo(x);
        Fi = single(log10(X + 1e-6)).';
        F{i} = single((Fi - base.mu) ./ base.sigma);
        Xc = sqrt(single(X).');
        Sc = sqrt(single(tablo(s)).');
        T{i} = [Sc, Xc] / (mean(Xc(:)) + eps('single'));
        if mod(i, 1000) == 0, fprintf('  %d / %d\n', i, n); end
    end
end

function [x, s] = karistir(s, b, v, sir)
% Arka plan konusmasini istenen seviyeye getirip ekler; tasma varsa ikisini kisar.
    b = b * sqrt(mean(s.^2)) / (sqrt(mean(b.^2)) + eps) / 10^(sir/20);
    x = s + b + v;
    g = min(1, 0.97 / max(abs(x)));
    x = x * g;  s = s * g;
end

function X = tablo(x)
% nsFeatures ile ayni STFT ayarlari, yalnizca genlik (257 x zaman)
    fs = 16000;  nfft = 512;  hop = 256;  z = zeros(nfft - hop, 1);
    X = abs(stft([z; x(:,1); z], fs, 'Window', hann(nfft, 'periodic'), ...
        'OverlapLength', nfft-hop, 'FFTLength', nfft, 'FrequencyRange', 'onesided'));
end

function loss = saLoss(Y, T)
% Y: agin ciktisi (maskenin karekoku), T: [temiz, gurultulu] genlik karekokleri.
% Kayip: (cikti x gurultulu - temiz)^2 ortalamasi.
    c  = finddim(Y, "C");                 % kanal (frekans) boyutu
    Y  = stripdims(Y);
    T  = stripdims(T);
    nF = size(Y, c);
    assert(size(T, c) == 2*nF, 'saLoss: beklenmeyen boyut. Y = [%s], T = [%s]', ...
        num2str(size(Y)), num2str(size(T)));
    iS = repmat({':'}, 1, ndims(T));  iX = iS;
    iS{c} = 1:nF;
    iX{c} = nF+1 : 2*nF;
    loss = mean((Y .* T(iX{:}) - T(iS{:})).^2, 'all');
end
