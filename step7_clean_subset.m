%% step7_clean_subset.m
% DNS gurultu dosyalari uzun kayitlarin numarali parcalaridir. step2 dosya
% bazinda ayirdigi icin ayni kaydin parcalari hem egitime hem teste dusmus.
% Bu betik, step5_full_eval'in KAYITLI sonuclarini kullanarak tablolari
% yalnizca gurultu kaydi egitimde hic gecmemis test kliplerinde yeniden hesaplar.
% Model calistirmaz, birkac saniye surer.

S = load('results_full_test.mat');            % R, T, models, sysNames, metricNames
R = S.R;  sys = string(S.sysNames);  met = string(S.metricNames);
oku = @(f) readtable(f, 'TextType', 'string', 'Delimiter', ',');
testRec = recId(S.T.noise_source);

% v2 egitim seti (M4 ve M5)
v2 = oku(fullfile('dataset_v2', 'train', 'metadata.csv'));
temiz = ~ismember(testRec, recId(v2.noise_source));
fprintf('v2 egitimiyle ortak gurultu kaydi olmayan test klibi: %d / %d\n', nnz(temiz), numel(temiz));

for k = 1:numel(S.models), fprintf('  M%d = %s\n', k, S.models{k}); end
tablo(R, sys, met, true(size(temiz)), 'TUM KLIPLER (eski tablo)');
tablo(R, sys, met, temiz, 'TEMIZ KLIPLER (M4 ve M5 icin gecerli)');

% Iyilesmenin guven araligi: ayni gurultu kaydindan gelen klipler birlikte secilir
fprintf('\nTemiz kliplerde gurultuluye gore iyilesme, ortalama [%%95 guven araligi]\n');
for m = [2 3 4]                               % SI-SDR, STOI, ViSQOL
    for j = numel(sys)-[2 1]                  % M4, M5
        d = R(temiz, j, m) - R(temiz, 1, m);
        c = guven(d, testRec(temiz));
        fprintf('  %-8s %s: %+.2f [%+.2f, %+.2f]\n', met(m), sys(j), mean(d, 'omitnan'), c(1), c(2));
    end
end
d = R(temiz, end-1, 2) - R(temiz, end-2, 2);
c = guven(d, testRec(temiz));
fprintf('  SI-SDR   M5 - M4: %+.2f [%+.2f, %+.2f]\n', mean(d, 'omitnan'), c(1), c(2));

% Eski veri setiyle egitilen M1-M3 icin de temiz olan klipler
f1 = fullfile('dataset', 'train', 'metadata.csv');
if isfile(f1)
    v1 = oku(f1);
    ortakKayit = ismember(testRec, recId(v1.noise_source));
    ortakKisi  = ismember(kisi(S.T.clean_source), kisi(v1.clean_source));
    hepsi = temiz & ~ortakKayit & ~ortakKisi;
    fprintf('\nEski egitim setiyle: ortak gurultu kaydi %d, ortak konusmaci %d klip\n', ...
        nnz(ortakKayit), nnz(ortakKisi));
    fprintf('Bes model icin de temiz klip: %d\n', nnz(hepsi));
    if nnz(hepsi) >= 30
        tablo(R, sys, met, hepsi, 'BES MODEL ICIN DE TEMIZ KLIPLER');
    end
else
    fprintf('\nEski dataset/train/metadata.csv bulunamadi; M1-M3 kontrol edilemedi.\n');
end

%% Yardimci fonksiyonlar
function r = recId(p)
% "..._validated_264889_3.wav" -> "264889"
    r = regexprep(p, '^.*[\\/]', '');               % klasoru at
    r = regexprep(r, '_\d+\.wav$', '');             % parca numarasini at
    r = regexprep(r, '^.*?_(\d+)(_.*)?$', '$1');    % kayit numarasi
end

function k = kisi(p)
% Konusmaci = ses dosyasinin bulundugu klasor
    k = regexprep(p, '^.*[\\/]([^\\/]+)[\\/][^\\/]+$', '$1');
end

function tablo(R, sys, met, idx, baslik)
    fprintf('\n=== %s: %d klip ===\n%-13s', baslik, nnz(idx), 'Sistem');
    fprintf('%16s', met);  fprintf('\n');
    for j = 1:numel(sys)
        fprintf('%-13s', sys(j));
        fprintf('%16.2f', reshape(mean(R(idx, j, :), 1, 'omitnan'), 1, []));
        fprintf('\n');
    end
end

function c = guven(d, rec)
    rng(0);
    [~, ~, g] = unique(rec);
    ok = ~isnan(d);
    n  = max(g);
    s  = accumarray(g(ok), d(ok), [n 1]);
    k  = accumarray(g(ok), 1, [n 1]);
    b  = zeros(2000, 1);
    for i = 1:2000
        q = randi(n, n, 1);
        b(i) = sum(s(q)) / sum(k(q));
    end
    b = sort(b);
    c = b([50 1950]);
end
