%% step5_full_eval.m
% Bir ya da birden cok modeli ayni kliplerde, yedi olcuyle karsilastirir.
%
% Genel kalite:
%   Genlik SNR (dB) : cikti spektrogrami temiz spektrograma ne kadar yakin (fazi yok sayar)
%   SI-SDR (dB)     : cikti dalga bicimi temiz dalga bicimine ne kadar yakin (faza duyarli)
%   STOI (0-1)      : konusmanin anlasilirligi
%   ViSQOL (1-5)    : kulaga algilanan kalite puani (MOS tahmini)
%
% Maskenin konusmaya ve gurultuye ayri ayri ne yaptigi:
%   SIR (dB)            : cikista konusmanin gurultuye orani (signal-to-interference ratio)
%   Gurultu azalt. (dB) : gurultu ne kadar kisildi. Yuksek = iyi
%   Konusma kaybi (dB)  : konusma ne kadar kisildi. DUSUK = iyi
%
% Gerekli dosyalar: nsFeatures.m, nsISTFT.m, nsPredictMask.m, nsToFreqImage.m

dataRoot  = 'dataset_v2';
splitName = 'test';                 % 'val': deneyler arasi karar | 'test': rapora girecek son olcum
nMax      = inf;                   % kac klip olculsun (hepsi icin: inf)
useVisqol = true;                  % false yaparsan cok daha hizli calisir

models = { ...
    'model_gru.mat'            % M1: maske kaybi, 256 hucre, 20 konusmaci
    'model_gru_sa.mat'         % M2: yeni kayip
    'model_gru512_sa.mat'      % M3: 512 hucre
    'v2_gru512_sa.mat'         % M4: 76 konusmaci, 20000 klip
    'v2_crn512_sa_full.mat'    % M5: evrisim eklendi (ana model)
    };

%% Hazirlik
fs = 16000;
root = fullfile(dataRoot, splitName);
T = readtable(fullfile(root, 'metadata.csv'), 'TextType', 'string', 'Delimiter', ',');
n = min(nMax, height(T));
T = T(1:n, :);

nM = numel(models);
L  = cell(nM, 1);
for k = 1:nM, L{k} = load(models{k}); end
sysNames = ["Gurultulu"; "M" + (1:nM)'; "Ideal maske"];
nSys = nM + 2;
metricNames = ["Genlik SNR", "SI-SDR", "STOI", "ViSQOL", "SIR", "Gurultu azalt.", "Konusma kaybi"];
nMet = numel(metricNames);
R = nan(n, nSys, nMet);            % klip x sistem x olcu

fprintf('Veri: %s/%s, %d klip\n', dataRoot, splitName, n);
for k = 1:nM, fprintf('  M%d = %s\n', k, models{k}); end

%% Olcum
tStart = tic;
for i = 1:n
    noisyFile = fullfile(root, 'noisy', T.file(i));
    cleanFile = fullfile(root, 'clean', T.file(i));
    [F, Mi, X, Sm] = nsFeatures(noisyFile, cleanFile);
    [~, ~, Sc]     = nsFeatures(cleanFile);        % temiz sesin karmasik STFT'si
    Nc = X - Sc;                                   % gurultunun karmasik STFT'si
    s = audioread(cleanFile);
    x = audioread(noisyFile);
    S = double(Sm).';

    % Her sistemin maskesi (gurultulu icin maske = 1)
    masks = cell(nSys, 1);
    masks{1} = ones(size(X));
    for k = 1:nM, masks{k+1} = nsPredictMask(L{k}, F); end
    masks{nSys} = double(Mi).';

    for j = 1:nSys
        M = masks{j};
        if j == 1
            y = x;                                 % gurultulu: oldugu gibi
        else
            y = nsISTFT(M .* X);
        end
        m = min(numel(y), numel(s));
        v = nan(1, nMet);
        v(1:4) = clipMetrics(y(1:m), s(1:m), M .* abs(X), S, fs, useVisqol);
        eS  = sum(abs(Sc(:)).^2);       eN  = sum(abs(Nc(:)).^2);
        eMS = sum(abs(M(:) .* Sc(:)).^2);  eMN = sum(abs(M(:) .* Nc(:)).^2);
        v(5) = 10*log10(eMS / (eMN + eps));        % SIR
        v(6) = 10*log10(eN  / (eMN + eps));        % gurultu azaltma
        v(7) = 10*log10(eS  / (eMS + eps));        % konusma kaybi
        R(i, j, :) = v;
    end

    if mod(i, 50) == 0, fprintf('%d / %d  (%.0f sn)\n', i, n, toc(tStart)); end
end

%% Ozet: tum klipler
avg = squeeze(mean(R, 1, 'omitnan'));              % sistem x olcu
fprintf('\n=== Ortalama (%d klip, %s) ===\n', n, splitName);
for block = {1:4, 5:7}
    cols = block{1};
    fprintf('%-13s', 'Sistem');  fprintf('%16s', metricNames(cols));  fprintf('\n');
    for j = 1:nSys
        fprintf('%-13s', sysNames(j));  fprintf('%16.2f', avg(j, cols));  fprintf('\n');
    end
    fprintf('\n');
end

%% SNR seviyesine gore (en yakin 5 dB'ye yuvarlanmis gruplar)
grp = round(T.snr_dB / 5) * 5;
levels = unique(grp);
for mIdx = [2 3 4 5]
    if mIdx == 4 && ~useVisqol, continue; end
    fprintf('--- %s, giris SNR seviyesine gore ---\n', metricNames(mIdx));
    fprintf('%-10s', 'Giris SNR');  fprintf('%13s', sysNames);  fprintf('%8s\n', 'klip');
    for g = 1:numel(levels)
        idx = grp == levels(g);
        fprintf('%4d dB   ', levels(g));
        fprintf('%13.2f', squeeze(mean(R(idx, :, mIdx), 1, 'omitnan')));
        fprintf('%8d\n', nnz(idx));
    end
    fprintf('\n');
end

save(sprintf('results_full_%s.mat', splitName), 'R', 'T', 'models', 'sysNames', 'metricNames');

%% Yardimci fonksiyon
function v = clipMetrics(y, s, Ymag, Smag, fs, useVisqol)
% y: degerlendirilen ses, s: temiz ses, Ymag/Smag: genlik spektrogramlari
    v = nan(1, 4);
    v(1) = 10*log10(sum(Smag(:).^2) / (sum((Ymag(:) - Smag(:)).^2) + eps));
    a    = (y' * s) / (s' * s + eps);               % en iyi olcek
    v(2) = 10*log10(sum((a*s).^2) / (sum((y - a*s).^2) + eps));
    try
        v(3) = stoi(y, s, fs);
    catch
    end
    if useVisqol
        try
            q = visqol(y, s, fs, Mode="speech", OutputMetric="MOS and NSIM", SearchWindowSize=0);
            v(4) = q(1);
        catch
        end
    end
end
