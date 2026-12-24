%% step6_realtime.m
% Modeli gercek kullanimdaki gibi calistirir: ses 16 ms'lik parcalar halinde
% gelir, her parca geldigi anda islenir. Iki soruyu cevaplar:
%   1) Hiz     : bir parca 16 ms'den kisa surede isleniyor mu?
%   2) Dogruluk: parca parca islemek, klibi tek seferde islemekle ayni sonucu
%                veriyor mu? (Vermiyorsa hiz olcumunun anlami yoktur.)
%
% Agin hesabi MATLAB'in predict fonksiyonu yerine dogrudan matris carpimlariyla
% yapilir (nsFastStep). Ag ve agirliklar AYNIDIR; sadece predict'in her cagrida
% yaptigi hazirlik isi ortadan kalkar. nsFastNet iki yontemin ayni maskeyi
% verdigini kontrol eder, vermiyorsa durur.
%
% Olcum tek islemci cekirdeginde yapilir, ekran karti kullanilmaz.
% Gerekli dosyalar: nsFeatures.m, nsISTFT.m, nsPredictMask.m, nsToFreqImage.m,
%                   nsFastNet.m, nsFastStep.m

modelFile = 'v2_crn512_sa_full.mat';
dataRoot  = 'dataset_v2';
nClips    = 10;                        % 10 klip = 2510 parca
nWarmup   = 50;                        % ilk parcalar olcume katilmaz (MATLAB isinma suresi)

fs = 16000;  nfft = 512;  hop = 256;
w    = hann(nfft, 'periodic');
wSum = w(1:hop).^2 + w(hop+1:end).^2;  % ust uste binen iki pencerenin toplami

%% Hazirlik
mdl = load(modelFile);
assert(~isfield(mdl, 'lookahead') || mdl.lookahead == 0, 'Bu betik ileriye bakissiz modeller icindir.');
mdl.net = dlupdate(@gather, mdl.net);  % agirliklari islemciye al
maskPower = 1;
if isfield(mdl, 'maskPower'), maskPower = mdl.maskPower; end

oldThreads = maxNumCompThreads(1);
restoreThreads = onCleanup(@() maxNumCompThreads(oldThreads));

files = dir(fullfile(dataRoot, 'test', 'noisy', '*.wav'));
files = files(1:min(nClips, numel(files)));

P = nsFastNet(mdl);                    % agirliklari duz matris olarak al
mu = single(mdl.mu);  sigma = single(mdl.sigma);
tAll  = [];
match = zeros(numel(files), 1);

%% Olcum
for i = 1:numel(files)
    f = fullfile(files(i).folder, files(i).name);
    x = audioread(f);
    x = x(1:floor(numel(x)/hop)*hop, 1);
    xp = [zeros(hop,1); x; zeros(hop,1)];
    nFrames = (numel(xp) - nfft)/hop + 1;

    h1 = zeros(P.nH, 1, 'single');     % GRU hafizalari her klipte sifirdan baslar
    h2 = h1;
    buf   = zeros(nfft, 1);            % son 32 ms'lik ses
    buf(hop+1:end) = xp(1:hop);
    tail  = zeros(hop, 1);             % onceki parcadan kalan yarim
    y     = zeros(nFrames*hop, 1);
    tClip = zeros(nFrames, 1);

    for t = 1:nFrames
        yeni = xp(t*hop + (1:hop));    % yeni gelen 16 ms

        t0 = tic;
        buf = [buf(hop+1:end); yeni];
        X   = fft(w .* buf);
        X   = X(1:nfft/2+1);
        F   = (single(log10(abs(X) + 1e-6)) - mu(:)) ./ sigma(:);
        [M, h1, h2] = nsFastStep(P, F, h1, h2);
        Y   = (double(M) .^ maskPower) .* X;
        seg = w .* real(ifft([Y; conj(Y(end-1:-1:2))]));
        y((t-1)*hop + (1:hop)) = (tail + seg(1:hop)) ./ wSum;
        tail = seg(hop+1:end);
        tClip(t) = toc(t0);
    end
    y = y(hop+1:end);

    % Ayni klibi tek seferde isle ve karsilastir
    [Fo, ~, Xo] = nsFeatures(f);
    yo = nsISTFT(nsPredictMask(mdl, Fo) .* Xo);
    n  = min(numel(y), numel(yo));
    match(i) = 10*log10(sum(yo(1:n).^2) / (sum((y(1:n) - yo(1:n)).^2) + eps));

    tAll = [tAll; tClip]; %#ok<AGROW>
    fprintf('%d / %d\n', i, numel(files));
end

%% Sonuc
ms = 1000 * sort(tAll(nWarmup+1:end));
butce = 1000 * hop / fs;
p99 = ms(ceil(0.99 * numel(ms)));
nPar = sum(cellfun(@numel, mdl.net.Learnables.Value));

fprintf('\n=== Gercek zamanli calisma (%s) ===\n', modelFile);
fprintf('Agirlik sayisi              : %.2f milyon\n', nPar/1e6);
fprintf('Parca basina sure butcesi   : %.1f ms\n', butce);
fprintf('Ortalama islem suresi       : %.2f ms\n', mean(ms));
fprintf('%%99''luk sure                : %.2f ms\n', p99);
fprintf('En uzun sure                : %.2f ms\n', ms(end));
fprintf('Butceyi asan parca          : %d / %d\n', nnz(ms > butce), numel(ms));
fprintf('Gercek zaman orani (RTF)    : %.3f  (1''in alti = yetisiyor)\n', mean(ms)/butce);
fprintf('Tek seferde islemeyle uyum  : en dusuk %.1f dB  (40 dB ustu = ayni sonuc)\n', min(match));

save('results_realtime.mat', 'ms', 'butce', 'match', 'modelFile', 'nPar');
clear restoreThreads
