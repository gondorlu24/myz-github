%% step5_quick_eval.m
% Egitilmis modeli 600 test klibinin TAMAMINDA dener ve sonuclari
% SNR seviyesine gore ozetler. Tek bir klip yaniltici olabilir;
% modelin gercek durumunu bu tablo gosterir.
%
% Olcu: genlik SNR (dB). Yuksek = temiz sese daha yakin.
%   Gurultulu : hic islem yapilmamis hali (baslangic noktasi)
%   Ag        : modelin ciktisi
%   Ideal     : ideal maske (ulasilabilecek ust sinir)

dataRoot  = 'dataset_v2';          % <-- kullanilacak veri seti
splitName = 'val';                 % <-- 'val': deneyler arasi karar icin
                                   %     'test': rapora girecek son olcum icin
modelFile = 'v2_crn256_sa_fast.mat';   % <-- olculecek model

L = load(modelFile);
fprintf('Model: %s | Veri: %s/%s\n', modelFile, dataRoot, splitName);
root = fullfile(dataRoot, splitName);
T = readtable(fullfile(root, 'metadata.csv'), 'TextType', 'string', 'Delimiter', ',');
n = height(T);

p = {'Window', hann(512,'periodic'), 'OverlapLength', 256, ...
     'FFTLength', 512, 'FrequencyRange', 'onesided'};
R = zeros(n, 3);                  % sutunlar: gurultulu, ag, ideal

for i = 1:n
    noisyFile = fullfile(root, 'noisy', T.file(i));
    cleanFile = fullfile(root, 'clean', T.file(i));

    [F, Mi, X, Sm] = nsFeatures(noisyFile, cleanFile);
    Mhat = nsPredictMask(L, F);
    Mi = double(Mi).';

    S = double(Sm).';
    magSNR = @(A) 10*log10(sum(S(:).^2) / sum((A(:) - S(:)).^2));
    R(i, :) = [magSNR(abs(X)), magSNR(Mhat .* abs(X)), magSNR(Mi .* abs(X))];

    if mod(i, 100) == 0, fprintf('%d / %d\n', i, n); end
end

%% Ozet tablo
fprintf('\nGenlik SNR (dB), %s seti ortalamasi\n', splitName);
fprintf('Giris SNR | Gurultulu |    Ag    |  Ideal  | Agin kazanci\n');
fprintf('----------+-----------+----------+---------+-------------\n');
levels = unique(T.snr_dB);
for k = 1:numel(levels)
    idx = T.snr_dB == levels(k);
    m = mean(R(idx, :), 1);
    fprintf('  %3d dB  |  %6.1f   |  %6.1f  | %6.1f  |   %+5.1f\n', levels(k), m(1), m(2), m(3), m(2) - m(1));
end
m = mean(R, 1);
fprintf('----------+-----------+----------+---------+-------------\n');
fprintf('  Hepsi   |  %6.1f   |  %6.1f  | %6.1f  |   %+5.1f\n', m(1), m(2), m(3), m(2) - m(1));
fprintf('\nAgin gurultuluya gore iyilestirdigi klip orani: %%%.0f\n', 100 * mean(R(:,2) > R(:,1)));

%% En cok ve en az iyilesen klipler (dinlemek icin)
gain = R(:, 2) - R(:, 1);
[~, order] = sort(gain, 'descend');
fprintf('\nEn cok iyilesen 3 klip : %s\n', strjoin(T.file(order(1:3)), ', '));
fprintf('En az iyilesen 3 klip  : %s\n', strjoin(T.file(order(end-2:end)), ', '));

[~, tag] = fileparts(modelFile);
save(['results_' tag '_' splitName '.mat'], 'R', 'T');
