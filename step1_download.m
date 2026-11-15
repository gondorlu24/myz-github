%% step1_download.m
% DNS-Challenge (DNS4) veri setinden kucuk bir alt kume indirir ve acar.
% Once doDownload = false ile calistir: sadece dosya boyutlarini gosterir.
% Boyutlar diskine uyuyorsa doDownload = true yapip tekrar calistir.
%
% Gereken: Windows 10+/macOS/Linux (curl ve tar komutlari hazir gelir).

doDownload = true;                        % false: sadece boyutlari goster
dataRoot   = fullfile(pwd, 'data');       % verinin inecegi klasor

baseURL = "https://dns4public.blob.core.windows.net/dns4archive/datasets_fullband";
blobs = [ ...
    "clean_fullband/datasets_fullband.clean_fullband.vctk_wav48_silence_trimmed_000.tar.bz2"
    "noise_fullband/datasets_fullband.noise_fullband.freesound_000.tar.bz2"
    ];

if ~isfolder(dataRoot), mkdir(dataRoot); end

for k = 1:numel(blobs)
    url = baseURL + "/" + blobs(k);
    [~, name, ext] = fileparts(blobs(k));
    archive = fullfile(dataRoot, name + ext);

    % --- Boyut kontrolu (indirmeden) ---
    [~, hdr] = system(sprintf('curl -sI "%s"', url));
    tok = regexp(hdr, '(?i)content-length:\s*(\d+)', 'tokens', 'once');
    if isempty(tok)
        fprintf('%s\n  Boyut okunamadi. Sunucu yaniti:\n%s\n', name + ext, hdr);
    else
        fprintf('%s\n  Arsiv boyutu: %.1f GB\n', name + ext, str2double(tok{1})/1e9);
    end

    if ~doDownload, continue; end

    % --- Indir (yarida kalirsa kaldigi yerden devam eder) ---
    fprintf('  Indiriliyor...\n');
    % x-ms-version basligi: sunucunun "kaldigi yerden devam" (byte range)
    % destegini acar. Baglanti koparsa dongu otomatik devam ettirir.
    status = 1;
    for attempt = 1:100
        status = system(sprintf( ...
            'curl -L -C - -H "x-ms-version: 2019-12-12" -o "%s" "%s"', archive, url));
        if status == 0, break; end
        fprintf('  Baglanti koptu, 10 sn sonra devam ediliyor (deneme %d)...\n', attempt);
        pause(10);
    end
    if status ~= 0
        error('Indirme basarisiz: %s', url);
    end

    % --- Ac ---
    fprintf('  Aciliyor (uzun surebilir)...\n');
    status = system(sprintf('tar -xjf "%s" -C "%s"', archive, dataRoot));
    if status ~= 0
        error('Arsiv acilamadi: %s', archive);
    end
    fprintf('  Tamam.\n');
end

if ~doDownload
    fprintf('\nHenuz bir sey indirilmedi. Boyutlar uygunsa doDownload = true yap.\n');
    fprintf('Not: acilmis veri, arsivin yaklasik 1.5-2 kati yer tutar.\n');
else
    fprintf('\nBitti. Arsiv (.tar.bz2) dosyalarini silebilirsin. Siradaki: step2_make_dataset.m\n');
end