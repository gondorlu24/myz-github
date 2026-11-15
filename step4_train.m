%% step4_train.m
% GRU tabanli maske tahmin agini kurar ve egitir.
%
% Gerekli dosyalar (ayni klasorde): nsFeatures.m, nsISTFT.m
% Gerekli veri: dataset/ klasoru (step2'nin ciktisi)
%
% ONCE quickTest = true ile calistir (birkac dakika surer, sadece her seyin
% calistigini kontrol eder). Hata yoksa false yapip asil egitimi baslat.

quickTest = false;                 % <-- deneme bitince false yap

% Kayip (loss) secimi:
%   "mask" : agin maskesi ideal maskeye benzesin (ilk deney)
%   "sa"   : maske UYGULANINCA cikan spektrogram temiz spektrograma benzesin
%            (signal approximation). Guclu kutucuklardaki hata daha cok sayilir.
lossType = "sa";

dataRoot  = 'dataset_v2';         % kullanilacak veri seti
numHidden = 512;                  % katmanlardaki hucre sayisi

if quickTest
    nTrain = 300;   nVal = 50;   maxEpochs = 2;
else
    nTrain = inf;   nVal = inf;  maxEpochs = 60;      % inf = hepsini kullan
end
miniBatch = 32;

%% 1) Ozellikleri cikar: her klip icin girdi (F) ve hedef maske (M)
fprintf('Egitim verisi hazirlaniyor...\n');
[XTrain, TTrain] = loadSplit(dataRoot, 'train', nTrain, lossType);
fprintf('Dogrulama verisi hazirlaniyor...\n');
[XVal, TVal] = loadSplit(dataRoot, 'val', nVal, lossType);
numFreq = size(XTrain{1}, 2);     % 257

%% 2) Girdiyi normalize et (her frekans icin ortalama 0, standart sapma 1)
% Ortalama ve sapma SADECE egitim verisinden hesaplanir, sonra hepsine uygulanir.
sumF = zeros(1, numFreq);  sumF2 = zeros(1, numFreq);  cnt = 0;
for i = 1:numel(XTrain)
    F = double(XTrain{i});
    sumF  = sumF  + sum(F, 1);
    sumF2 = sumF2 + sum(F.^2, 1);
    cnt   = cnt + size(F, 1);
end
mu    = sumF / cnt;
sigma = sqrt(sumF2 / cnt - mu.^2);
normalize = @(F) single((F - mu) ./ sigma);
XTrain = cellfun(normalize, XTrain, 'UniformOutput', false);
XVal   = cellfun(normalize, XVal,   'UniformOutput', false);

%% 3) Agin yapisi
% Girdi : bir zaman diliminin 257 frekans degeri
% Cikti : ayni zaman dilimi icin 257 maske degeri (0-1)
% GRU katmanlari "hafiza" tasir: her an karar verirken onceki anlari hatirlar,
% gelecege bakmaz. Bu sayede ag gercek zamanli calismaya uygundur.
layers = [
    sequenceInputLayer(numFreq)
    fullyConnectedLayer(numHidden)
    reluLayer
    gruLayer(numHidden)
    gruLayer(numHidden)
    fullyConnectedLayer(numFreq)
    sigmoidLayer                  % ciktiyi 0-1 arasina sikistirir
    ];

%% 4) Egitim ayarlari
itersPerEpoch = floor(numel(XTrain) / miniBatch);
options = trainingOptions("adam", ...
    MaxEpochs            = maxEpochs, ...
    MiniBatchSize        = miniBatch, ...
    InitialLearnRate     = 1e-3, ...
    LearnRateSchedule    = "piecewise", ...
    LearnRateDropPeriod  = 10, ...
    LearnRateDropFactor  = 0.5, ...
    GradientThreshold    = 5, ...
    Shuffle              = "every-epoch", ...
    ValidationData       = {XVal, TVal}, ...
    ValidationFrequency  = itersPerEpoch, ...
    ValidationPatience   = 10, ...
    OutputNetwork        = "best-validation", ...
    ExecutionEnvironment = "auto", ...
    Plots                = "training-progress", ...
    Verbose              = true);

%% 5) Egit
if lossType == "sa"
    lossFcn   = @saLoss;          % dosyanin sonunda tanimli
    maskPower = 2;                % ag maskenin karekokunu uretir; maske = cikti^2
else
    lossFcn   = "mse";
    maskPower = 1;
end
tic;
[net, info] = trainnet(XTrain, TTrain, layers, lossFcn, options);
trainMinutes = toc / 60;
fprintf('Egitim suresi: %.1f dakika\n', trainMinutes);

%% 6) Kaydet
if quickTest
    modelFile = 'model_gru_quicktest.mat';
else
    modelFile = sprintf('v2_gru%d_%s.mat', numHidden, lossType);
end
save(modelFile, 'net', 'mu', 'sigma', 'info', 'trainMinutes', 'maskPower', 'lossType');
fprintf('Model kaydedildi: %s\n', modelFile);

%% 7) Hizli kontrol: bir test klibinde dene
clipName  = 'test_00002.wav';     % SNR = 0 dB
noisyFile = fullfile(dataRoot, 'test', 'noisy', clipName);
cleanFile = fullfile(dataRoot, 'test', 'clean', clipName);

[F, Mideal, X] = nsFeatures(noisyFile, cleanFile);
Mhat = predict(net, dlarray(normalize(F), "TC"));
Mhat = double(gather(extractdata(Mhat))) .^ maskPower;
if size(Mhat, 1) ~= size(X, 1), Mhat = Mhat.'; end     % 257 x zaman olsun

s  = audioread(cleanFile);
x  = audioread(noisyFile);
y  = nsISTFT(Mhat .* X);                 % agin ciktisi
yi = nsISTFT(double(Mideal).' .* X);     % ideal maske (ust sinir)
n  = min([numel(s), numel(x), numel(y), numel(yi)]);
s = s(1:n);  x = x(1:n);  y = y(1:n);  yi = yi(1:n);

S = abs(stft(s, 16000, 'Window', hann(512,'periodic'), 'OverlapLength', 256, ...
             'FFTLength', 512, 'FrequencyRange', 'onesided'));
magSNR = @(A) 10*log10(sum(S(:).^2) / sum((A(:) - S(:)).^2));

fprintf('\n%s (0 dB) uzerinde genlik SNR:\n', clipName);
fprintf('  Gurultulu (islem yok): %5.1f dB\n', magSNR(abs(X)));
fprintf('  Ag ciktisi           : %5.1f dB\n', magSNR(Mhat .* abs(X)));
fprintf('  Ideal maske (sinir)  : %5.1f dB\n', magSNR(double(Mideal).' .* abs(X)));

figure('Name', 'step4: maske karsilastirma');
subplot(2,1,1); imagesc(double(Mideal).', [0 1]); axis xy; title('Ideal maske');
subplot(2,1,2); imagesc(Mhat, [0 1]);             axis xy; title('Agin tahmin ettigi maske');

% Dinlemek icin (gurultulu -> ag ciktisi -> temiz):
%   sound(x, 16000); pause(4.5); sound(y, 16000); pause(4.5); sound(s, 16000);

%% Yardimci fonksiyonlar
function [F, T] = loadSplit(root, sp, nMax, lossType)
% F: ag girdileri. T: hedefler.
%   "mask" icin T = ideal maske                         (zaman x 257)
%   "sa"   icin T = [temiz genlik, gurultulu genlik]    (zaman x 514)
%          Genliklerin karekoku alinir (cok guclu kutucuklar kaybi tek basina
%          belirlemesin diye) ve her klip kendi ortalamasina bolunur
%          (kisik ve yuksek sesli klipler esit agirlikta olsun diye).
    files = dir(fullfile(root, sp, 'noisy', '*.wav'));
    n = min(nMax, numel(files));
    F = cell(n, 1);  T = cell(n, 1);
    for i = 1:n
        [F{i}, M, X, Sm] = nsFeatures(fullfile(root, sp, 'noisy', files(i).name), ...
                                      fullfile(root, sp, 'clean', files(i).name));
        if lossType == "sa"
            Xc = sqrt(single(abs(X)).');
            Sc = sqrt(Sm);
            g  = mean(Xc(:)) + eps('single');
            T{i} = [Sc, Xc] / g;
        else
            T{i} = M;
        end
        if mod(i, 1000) == 0, fprintf('  %d / %d\n', i, n); end
    end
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
