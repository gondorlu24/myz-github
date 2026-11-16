function y = nsISTFT(Y)
% nsISTFT  Karmasik STFT matrisinden (257 x zaman) sese geri doner.
%          nsFeatures ile ayni ayarlari kullanir.

    fs = 16000;  nfft = 512;  hop = 256;
    win = hann(nfft, 'periodic');
    y = real(istft(double(Y), fs, 'Window', win, 'OverlapLength', nfft-hop, ...
                   'FFTLength', nfft, 'FrequencyRange', 'onesided'));
    pad = nfft - hop;                 % nsFeatures'in basa ve sona ekledigi sifirlar
    y = y(pad+1 : end-pad);
end
