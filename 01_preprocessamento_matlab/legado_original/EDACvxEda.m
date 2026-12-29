% for kSignal = [2 5:13 17:20]
 %for kSignal = 1
for kSignal = 1
    disp(['Lendo arquivo ' num2str(kSignal)]);
    [origSignal,Fs,tm] = rdsamp(['Subject' num2str(kSignal) '_AccTempEDA.hea']);
    %Fs = 8;
%     origSignal = origSignal(4000:14000,:)
%     tm = tm(4000:14000)
    signalOrig = origSignal(:,5);
%     signal = movmean(origSignal(:,5),8);
%     h = firls(50,[0 1/8 1/2 1],[1 1 0 0]);
    h = fir1(100,0.125,'low');
    signal = filtfilt(h,1,signalOrig);
    signalNormZ=zscore(signal);
    signalNorm = signal/norm(signal);
%     figure,
%     plot(signal);
%     hold on
%     plot(signalNormZ)
%     plot(signal/norm(signal))
%     title("Sinal Normalizado")
%     legend('Sinal Original','Sinal Normalizado(ZScore)','Sinal Normalizado')
%     hold off

[r, p, t, l, d, e, obj] = cvxEDA(signal, 1/Fs);
figure,
subplot(4,1,1);
plot(tm,signal,'b','LineWidth',1.5);
title('Sinal Original')
ylabel('Amplitude')
%tm = (1:length(y))'/Fs;
subplot(4,1,2);
plot(tm,t,'r','LineWidth',1.5);
title('Componente Tônica')
ylabel('Amplitude')
%plot(tm, signal,'r')
subplot(4,1,3);
plot(tm, r,'k','LineWidth',1.5);
title('Componente Fásica')
ylabel('Amplitude')
subplot(4,1,4);
plot(tm,e,'LineWidth',1.5);
title('Erro')
ylabel('Amplitude')
%plot(tm, p,'g')
%plot(tm, t,'k')

    
    audiowrite(['edaCvx' num2str(kSignal) '.wav'],r+e,8);
    %save('cvxEDA_Results.mat')

end
