%% step2_make_dataset.m
% Indirilen temiz konusma + gurultu dosyalarindan 16 kHz'lik
% gurultulu/temiz egitim ciftleri uretir.
%
% Cikti:
%   dataset_v2/train/clean, dataset_v2/train/noisy
%   dataset_v2/val/clean,   dataset_v2/val/noisy
%   dataset_v2/test/clean,  dataset_v2/test/noisy
%   dataset_v2/<sp>/metadata.csv  (her klibin SNR'i, konusmaci ve gurultu dosyasi)
%
% Konusmacilar ve gurultu dosyalari train/val/test arasinda ayrik tutulur.
% Ancak gurultu dosyalari uzun kayitlarin parcalaridir ve ayni kaydin parcalari
% farkli kumelere dusebilir. Bu etki step7_clean_subset.m ile ayiklanir.

rng(0);                                   % tekrar uretilebilirlik

%% Ayarlar
dataRoot = fullfile(pwd, 'data');         % step1'in indirdigi yer
outRoot  = fullfile(pwd, 'dataset_v2');    % v2: daha cok konusmaci, daha cok klip
fs       = 16000;                         % hedef ornekleme frekansi
clipDur  = 4;                             % saniye
nClips   = struct('train', 20000, 'val', 1000, 'test', 1200);  % ~22 saat egitim
snrRange = [-5 20];                       % train/val: bu aralikta rastgele (dB)
testSNRs = [-5 0 5 10 15 20];             % test: sabit seviyeler (tablo icin)

%% Dosyalari bul
allFiles = dir(fullfile(dataRoot, '**', '*.wav'));
paths    = string(fullfile({allFiles.folder}, {allFiles.name}))';
isNoise  = contains(paths, 'noise_fullband');
isClean  = contains(paths, 'clean_fullband') | contains(paths, 'vctk');
cleanFiles = paths(isClean & ~isNoise);
noiseFiles = paths(isNoise);
fprintf('Temiz dosya: %d, gurultu dosyasi: %d\n', numel(cleanFiles), numel(noiseFiles));
assert(~isempty(cleanFiles) && ~isempty(noiseFiles), ...
    'Dosya bulunamadi. dataRoot yolunu ve klasor adlarini kontrol et.');

%% Konusmaciya gore ayir (konusmaci = dosyanin bulundugu klasorun adi)
[~, spk] = fileparts(fileparts(cleanFiles));     % R2020b ve sonrasi
speakers = unique(spk);
speakers = speakers(randperm(numel(speakers)));
fprintf('Konusmaci sayisi: %d\n', numel(speakers));
assert(numel(speakers) >= 5, 'Ayrik bolme icin en az 5 konusmaci gerekli.');

nSpk   = numel(speakers);
nValS  = max(1, round(0.1*nSpk));
nTestS = max(1, round(0.1*nSpk));
spkSp.test  = speakers(1:nTestS);
spkSp.val   = speakers(nTestS+1 : nTestS+nValS);
spkSp.train = speakers(nTestS+nValS+1 : end);

noiseFiles = noiseFiles(randperm(numel(noiseFiles)));
nN     = numel(noiseFiles);
nValN  = max(1, round(0.1*nN));
nTestN = max(1, round(0.1*nN));
noiseSplit.test  = noiseFiles(1:nTestN);
noiseSplit.val   = noiseFiles(nTestN+1 : nTestN+nValN);
noiseSplit.train = noiseFiles(nTestN+nValN+1 : end);

%% Uret
N = clipDur * fs;
for sp = ["train" "val" "test"]
    inSplit = ismember(spk, spkSp.(sp));
    cFiles  = cleanFiles(inSplit);
    cSpk    = spk(inSplit);
    nFiles = noiseSplit.(sp);
    cleanDir = fullfile(outRoot, sp, 'clean');
    noisyDir = fullfile(outRoot, sp, 'noisy');
    if ~isfolder(cleanDir), mkdir(cleanDir); end
    if ~isfolder(noisyDir), mkdir(noisyDir); end

    n = nClips.(sp);
    meta = table('Size', [n 4], ...
        'VariableTypes', {'string','double','string','string'}, ...
        'VariableNames', {'file','snr_dB','clean_source','noise_source'});

    fprintf('%s: %d klip uretiliyor...\n', sp, n);
    for i = 1:n
        % --- temiz konusma: N ornege ulasana kadar ayni konusmacidan ekle ---
        idx   = randi(numel(cFiles));
        cFile = cFiles(idx);
        same  = cFiles(cSpk == cSpk(idx));
        s = readSegment(cFile, clipDur, fs);
        tries = 0;
        while (numel(s) < N || rms(s) < 1e-3) && tries < 20
            if rms(s) < 1e-3, s = []; end          % sessiz parcayi at
            s = [s; readSegment(same(randi(numel(same))), clipDur, fs)]; %#ok<AGROW>
            tries = tries + 1;
        end
        if numel(s) < N, s(end+1:N) = 0; end
        s = s(1:N);

        % --- gurultu: sessiz olmayan bir parca bul, kisaysa tekrarla ---
        v = [];
        tries = 0;
        while (isempty(v) || rms(v) < 1e-4) && tries < 20
            nFile = nFiles(randi(numel(nFiles)));
            v = readSegment(nFile, clipDur, fs);
            tries = tries + 1;
        end
        if numel(v) < N, v = repmat(v, ceil(N/numel(v)), 1); end
        v = v(1:N);

        % --- hedef SNR'a gore karistir ---
        if sp == "test"
            snr = testSNRs(mod(i-1, numel(testSNRs)) + 1);
        else
            snr = snrRange(1) + rand * diff(snrRange);
        end
        v = v * (rms(s) / (rms(v) + eps)) / 10^(snr/20);
        x = s + v;

        % --- rastgele seviye + kirpilmayi (clipping) onle; ayni kazanc ikisine de ---
        g = 10^(-(5 + 20*rand)/20) / (max(abs(x)) + eps);   % tepe: -5 ile -25 dBFS
        x = x * g;
        s = s * g;

        name = sprintf('%s_%05d.wav', sp, i);
        audiowrite(fullfile(cleanDir, name), s, fs);
        audiowrite(fullfile(noisyDir, name), x, fs);
        meta(i, :) = {name, snr, cFile, nFile};

        if mod(i, 1000) == 0, fprintf('  %d / %d\n', i, n); end
    end
    writetable(meta, fullfile(outRoot, sp, 'metadata.csv'));
end
fprintf('Bitti. Veri seti: %s\n', outRoot);

%% Hizli kontrol: bir ornegi dinle ve ciz
[xc, ~] = audioread(fullfile(outRoot, 'train', 'clean', 'train_00001.wav'));
[xn, ~] = audioread(fullfile(outRoot, 'train', 'noisy', 'train_00001.wav'));
figure;
subplot(2,1,1); spectrogram(xc, hann(512,'periodic'), 256, 512, fs, 'yaxis'); title('Temiz');
subplot(2,1,2); spectrogram(xn, hann(512,'periodic'), 256, 512, fs, 'yaxis'); title('Gurultulu');
% Dinlemek icin:  sound(xn, fs);  pause(4.5);  sound(xc, fs);

%% Yardimci fonksiyon
function x = readSegment(file, durSec, fs)
% Dosyadan rastgele bir parca okur (en fazla durSec saniye), monoya cevirir,
% fs'e yeniden ornekler. Dosya kisaysa tamamini dondurur.
% Dosya bozuksa (ornegin yarim acilmis bir arsivden kaldiysa) bos dondurur;
% ana dongu o zaman baska bir dosya dener.
    try
        info  = audioinfo(file);
        nNeed = ceil(durSec * info.SampleRate);
        if info.TotalSamples > nNeed
            start = randi(info.TotalSamples - nNeed + 1);
            x = audioread(file, [start, start + nNeed - 1]);
        else
            x = audioread(file);
        end
        x = mean(x, 2);
        if info.SampleRate ~= fs
            x = resample(x, fs, info.SampleRate);
        end
    catch
        x = zeros(0, 1);
    end
end
