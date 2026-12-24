%% step6_realtime.m
% Modeli gercek kullanimdaki gibi calistirir: ses 16 ms'lik parcalar halinde
% gelir, her parca geldigi anda islenir. Iki soruyu cevaplar:
%   1) Hiz     : bir parca 16 ms'den kisa surede isleniyor mu?
%   2) Dogruluk: parca parca islemek, klibi tek seferde islemekle ayni sonucu
%                veriyor mu? (Vermiyorsa hiz olcumunun anlami yoktur.)
%
% Agin hesabi MATLAB'in predict fonksiyonu yerine dogrudan matris carpimlariyla
% yapilir (nsStep). Ag ve agirliklar AYNIDIR; sadece predict'in her cagrida
% yaptigi hazirlik isi ortadan kalkar. Betik basta iki yontemin ayni maskeyi
% verdigini kontrol eder, vermiyorsa durur.
%
% Olcum tek islemci cekirdeginde yapilir, ekran karti kullanilmaz.
% Gerekli dosyalar: nsFeatures.m, nsISTFT.m, nsPredictMask.m, nsToFreqImage.m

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

P = nsGetWeights(mdl.net);             % agirliklari duz matris olarak al
P = nsCheckVariant(P, mdl, fullfile(files(1).folder, files(1).name));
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
        [M, h1, h2] = nsStep(P, F, h1, h2);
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

%% Yardimci fonksiyonlar
function P = nsGetWeights(net)
% Agirliklari agdan cikarir: 3 evrisim, 1 tam bagli, 2 GRU, 1 tam bagli katman.
    v = cellfun(@(a) single(gather(extractdata(a))), net.Learnables.Value, 'UniformOutput', false);
    assert(numel(v) == 16, 'Bu betik evrisimli (crn) model bekliyor.');
    strides = [1 2 2];
    n = 257;
    for c = 1:3
        W = v{2*c-1};
        k = size(W, 1);  nOut = size(W, 3);
        P.W{c} = reshape(W, [], nOut);
        P.b{c} = reshape(v{2*c}, 1, []);
        nNew = ceil(n / strides(c));
        P.idx{c} = (0:nNew-1)' * strides(c) + (1:k);   % her cikis noktasinin baktigi komsular
        n = nNew;
    end
    P.W1 = v{7};    P.b1 = v{8}(:);
    P.g1 = {v{9},  v{10}, v{11}(:)};
    P.g2 = {v{12}, v{13}, v{14}(:)};
    P.W2 = v{15};   P.b2 = v{16}(:);
    P.nH = size(P.g1{2}, 2);
    P.flipZ = false;  P.rowFlat = false;
end

function [m, h1, h2] = nsStep(P, f, h1, h2)
% Tek bir zaman dilimi: f (257 x 1) girer, m (257 x 1) maske cikar.
    a = f;
    for c = 1:3
        z = zeros(2, size(a, 2), 'single');
        a = [z; a; z];
        id = P.idx{c};
        a = max(reshape(a(id(:), :), size(id, 1), []) * P.W{c} + P.b{c}, 0);
    end
    if P.rowFlat, a = a.'; end
    a  = max(P.W1 * a(:) + P.b1, 0);
    h1 = nsGRU(P.g1, a,  h1, P.flipZ);
    h2 = nsGRU(P.g2, h1, h2, P.flipZ);
    m  = 1 ./ (1 + exp(-(P.W2 * h2 + P.b2)));
end

function h = nsGRU(g, x, h, flipZ)
    n = numel(h);
    a = g{1} * x + g{3};
    b = g{2} * h;
    r = 1 ./ (1 + exp(-(a(1:n) + b(1:n))));
    z = 1 ./ (1 + exp(-(a(n+1:2*n) + b(n+1:2*n))));
    c = tanh(a(2*n+1:end) + r .* b(2*n+1:end));
    if flipZ, z = 1 - z; end
    h = (1 - z) .* h + z .* c;
end

function P = nsCheckVariant(P, mdl, file)
% Hesabin MATLAB'in kendi predict sonucuyla ayni oldugunu dogrular.
    F   = nsFeatures(file);
    Fn  = single((F(1:60, :) - mdl.mu) ./ mdl.sigma);
    ref = squeeze(double(gather(extractdata(predict(mdl.net, dlarray(Fn, "TC"))))));
    if size(ref, 2) ~= 257, ref = ref.'; end
    best = inf;
    for flipZ = [false true]
        for rowFlat = [false true]
            Q = P;  Q.flipZ = flipZ;  Q.rowFlat = rowFlat;
            h1 = zeros(P.nH, 1, 'single');  h2 = h1;
            out = zeros(size(ref));
            for t = 1:size(Fn, 1)
                [m, h1, h2] = nsStep(Q, Fn(t, :).', h1, h2);
                out(t, :) = m;
            end
            err = max(abs(out(:) - ref(:)));
            if err < best, best = err;  bestP = Q; end
        end
    end
    fprintf('predict ile en buyuk maske farki: %.1e\n', best);
    assert(best < 1e-3, 'Hizli hesap predict ile ayni sonucu vermedi. Bu mesaji gonder.');
    P = bestP;
end
