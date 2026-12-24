%% step12_two_talkers.m
% Arka plandaki gurultu baska bir konusmaysa model ne yapiyor?
%
% Test setindeki iki farkli konusmaci karistirilir: biri ana konusmaci, digeri
% arka plan. SIR, ana konusmacinin arka plandakinden kac dB guclu oldugudur.
% Karsilastirma icin ayni ana konusma, ayni seviyede gurultuyle de olculur.
%
% Gerekli dosyalar: nsFeatures.m, nsISTFT.m, nsPredictMask.m, nsToFreqImage.m

modeller  = {'v2_crn512_sa_full.mat', 'v2_crn512_talker.mat'};   % M5, M6
nCift     = 100;                       % her seviye icin konusma cifti
sirler    = [0 5 10 20];               % dB

rng(2);
fs    = 16000;
kok   = fullfile('dataset_v2', 'test');
T     = readtable(fullfile(kok, 'metadata.csv'), 'TextType', 'string', 'Delimiter', ',');
kisi  = regexprep(T.clean_source, '^.*[\\/]([^\\/]+)[\\/][^\\/]+$', '$1');
modeller = modeller(cellfun(@isfile, modeller));
nM    = numel(modeller);
mdl   = cellfun(@load, modeller, 'UniformOutput', false);
cikis = 'iki_konusmaci';
if ~isfolder(cikis), mkdir(cikis); end

ana = randi(height(T), nCift, 1);
R   = zeros(nCift, numel(sirler), 2, 4, nM);   % 4. boyut: azalma, ana kayip, SI-SDR once, sonra
for i = 1:nCift
    digerleri = find(kisi ~= kisi(ana(i)));
    j = digerleri(randi(numel(digerleri)));
    s = audioread(fullfile(kok, 'clean', T.file(ana(i))));
    b = audioread(fullfile(kok, 'clean', T.file(j)));                       % diger konusmaci
    v = audioread(fullfile(kok, 'noisy', T.file(ana(i)))) - s;              % klibin gurultusu
    s = s * 0.05 / rms(s);
    for k = 1:numel(sirler)
        for tur = 1:2
            if tur == 1, a = b; else, a = v; end
            a = a * rms(s) / rms(a) / 10^(sirler(k)/20);
            x = s + a;
            [F, X] = tablo(x, fs);
            [~, S] = tablo(s, fs);
            A = X - S;
            for q = 1:nM
                M = nsPredictMask(mdl{q}, F);
                y = nsISTFT(M .* X);
                R(i, k, tur, :, q) = [enerji(A) - enerji(M .* A), enerji(S) - enerji(M .* S), ...
                                      siSdr(x, s), siSdr(y, s)];
                if i == 1 && tur == 1
                    ad = fullfile(cikis, sprintf('ornek_%02ddB', sirler(k)));
                    audiowrite([ad '_girdi.wav'], x, fs);
                    [~, mAd] = fileparts(modeller{q});
                    audiowrite([ad '_' mAd '.wav'], y, fs);
                end
            end
        end
    end
    if mod(i, 25) == 0, fprintf('%d / %d\n', i, nCift); end
end

turAdi = ["konusma" "gurultu"];
for q = 1:nM
    fprintf('\n=== %s ===\n%-9s %-9s %20s %18s %15s %15s\n', modeller{q}, 'Arka plan', 'Seviye', ...
        'Arka plan azalmasi', 'Ana ses kaybi', 'SI-SDR once', 'SI-SDR sonra');
    for tur = 1:2
        for k = 1:numel(sirler)
            m = squeeze(mean(R(:, k, tur, :, q), 1));
            fprintf('%-9s %3d dB    %17.1f dB %15.1f dB %12.1f dB %12.1f dB\n', turAdi(tur), sirler(k), m);
        end
    end
end
save('results_two_talkers.mat', 'R', 'modeller', 'sirler', 'ana', 'turAdi');

%% Yardimci fonksiyonlar
function [F, X] = tablo(x, fs)
% nsFeatures dosya okudugu icin ses gecici bir dosyadan gecirilir.
    f = [tempname '.wav'];
    audiowrite(f, x, fs, 'BitsPerSample', 64);
    [F, ~, X] = nsFeatures(f);
    delete(f);
end

function e = enerji(Z)
    e = 10*log10(sum(abs(Z(:)).^2) + eps);
end

function v = siSdr(y, s)
    n = min(numel(y), numel(s));  y = y(1:n);  s = s(1:n);
    a = (y' * s) / (s' * s);
    v = 10*log10(sum((a*s).^2) / sum((y - a*s).^2));
end
