for kSignal = [9]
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
   

figure,
[fasica, p, tonica, l, d, e, obj] = cvxEDA(signal, 1/Fs);
% figure,
% subplot(4,1,1);
% plot(tm,signal,'b');
% set(gca,"FontSize",15);'
% title('Sinal Original','FontSize',24);
% ylabel('Amplitude','FontSize',18);
% %tm = (1:length(y))'/Fs;
% subplot(4,1,2);
% plot(tm,t,'r');
% set(gca,"FontSize",15);
% title('Componente Tônica (CVXEDA)','FontSize',24)
% ylabel('Amplitude','FontSize',18);
% %plot(tm, signal,'r')
% subplot(4,1,3);
% plot(tm, fasica,'k');
% set(gca,"FontSize",15);
% title('Componente Fásica (CVXEDA)','FontSize',24)
% ylabel('Amplitude','FontSize',18);
% subplot(4,1,4);
% plot(tm,e);
% set(gca,"FontSize",15);
% title('Erro','FontSize',24)
% ylabel('Amplitude','FontSize',18);
% xlabel('Tempo','FontSize',18)
% %plot(tm, p,'g')
% %plot(tm, t,'k')

    
    %audiowrite(['edaCvx' num2str(kSignal) '.wav'],r+e,8);
    %save('cvxEDA_Results.mat')
kBlockSize=1;
ibS=0
for blockSize = [128]
    ibS = ibS + 1;
%     if (kSignal==7 || kSignal==17)
%         blockSize = 128;
%     elseif (kSignal==2 || kSignal==9 || kSignal==10 || kSignal==12 || kSignal==13)
%         blockSize = 256;
%     else
%         blockSize = 512;
%     end
    
    nBlock = ceil(length(signal)/blockSize);
    % signal = [signal; zeros(nBlock*blockSize-length(signal),1)];
    % nBlock = 1;
%     r = zeros(blockSize,1);
    chosenR = zeros(blockSize,1);
    ap = zeros(length(signal),1);
    normBlock = zeros(nBlock,1);
    % discBeta = 10^(-3)*(-1:0.001:1);
    fl = 0;
    % alpha=-10:0.001:10;
    % beta=-10:0.001:10;
    disp('Calculando mínimos quadrados');
    
    for kBlock = 1:nBlock
        disp(['Bloco: ' num2str(kBlock)]);
        ini = blockSize*(kBlock-1)+1;
        fim = blockSize*kBlock;

        if kBlock == ceil(length(signal)/blockSize)
            v = signal(ini:end);
            t = tm(ini:end);
        else
            v = signal(ini:fim);
            t = tm(ini:fim);
        end
        
        r = zeros(length(v),1);
        
        if (kBlock == 1)
%             X = [ones(length(t),1) (length(t-1)*t/max(t))];
            [r beta] = OLS(Fs.*t-min(Fs.*t),v,0);
            alpha = r(end);
%             figure
%             plot(r)
%             hold on
%             plot(v)
%             hold off
%             pause
              disp(beta)
              
        elseif (kBlock == ceil(length(signal)/blockSize))
            [r beta] = OLS(Fs.*t-min(Fs.*t),v-alpha,1);
%             r = OLS(Fs.*t,v);
%             figure
%             plot(r)
%             hold on
%             plot(r+alpha)
%             plot(v)
%             hold off
            r = r+alpha;
            alpha = r(end);
%             pause
        else
            [r beta] = OLS(Fs.*t-min(Fs.*t),v-alpha,1);
%             figure
%             plot(r);
%             hold on
%             plot(r+alpha);
%             plot(v)
%             hold off
            r = r+alpha;
            alpha = r(end);
%             pause
%             r = OLS(Fs.*t,v);
%             figure
%             hold on
%             plot(t,r)
%             plot(t,v)
%             hold off
%             pause
        end
        
%         chosenAlpha(kBlock) = alphaList(vr2==min(vr2));
%         chosenBeta(kBlock) = betaList(vr2==min(vr2));

%         for i = 1:blockSize
%             chosenR(i,kBlock) = chosenAlpha(kBlock) + chosenBeta(kBlock)*i;
%         end

%         for i = 1:blockSize
%             chosenR(i,kBlock) = r';
%         end

        if kBlock == ceil(length(signal)/blockSize)
            ap(ini:end) = v-r';
        else
            ap(ini:fim) = v-r';
        end
 
    
    end
%      disp('Gerando gráficos');
     figure,
    subplot(3,1,1);
    plot(tm,signal,'k');
    set(gca,"FontSize",15);
    title('Sinal Original','FontSize',24);
    %title('Sinal Original','FontSize',24);
    ylabel('Amplitude','FontSize',18);
    %tm = (1:length(y))'/Fs;
    subplot(3,1,2);
    plot(tm,signal-ap,'b');
    hold on
    plot(tm,tonica,'r');
    hold off
    set(gca,"FontSize",15);
    title('Componente Tônica','FontSize',24);
    ylabel('Amplitude','FontSize',18);
    legend('MMQ','cvxEDA');
    %plot(tm, signal,'r')
    subplot(3,1,3);
    plot(tm, fasica,'r');
    hold on
    plot(tm,signal-((signal-ap)),'b')
    hold off
    set(gca,"FontSize",15);
    legend('MMQ','cvxEDA');
    title('Componente Fásica','FontSize',24)
    ylabel('Amplitude','FontSize',18);
%     subplot(4,1,4);
%     plot(tm,signal-((signal-ap)));
%     hold on 
%     plot(tm,e);
%     hold off
%     ylabel('Amplitude','FontSize',18);
%     set(gca,"FontSize",15);
%     title('Erro','FontSize',24)
         xlabel('Tempo','FontSize',18)
    legend('cvxEDA','MMQ');
    ap = ap + abs(min(ap));


% subplot(5,1,kBlockSize);
% set(gca,"FontSize",15)
%     plot(tm,signal);
%     hold on
%     plot(tm, signal-ap);
%     hold off
%     title(['Componente Tônica: ' num2str(blockSize) ' Amostras' ],'FontSize',18)
%     xlabel('Tempo','FontSize',16);
%     ylabel('Amplitude', 'FontSize',16);
    erroMmq = signal-((signal-ap));
    snrCvx(kSignal) = snr(signal,signal-tonica);
    snrMmq(kSignal,kBlockSize) = snr(signal,erroMmq);
    kBlockSize = kBlockSize +1;
    end
end