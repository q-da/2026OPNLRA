clc
clear

ranknum=[20,30,40,50];
epsilon=1e-3;
maxiter=200;
numdata=5;
re=zeros(length(ranknum),10,numdata);%用于存储结果
NKN=10;%kmeans聚类的次数
err_EPRN={};
rel_change_EPRN={};
for dataiter=1:numdata
    if dataiter==1
        load('USPS_11000_16x16.mat')
        fea=fea1;

        gnd=gnd1;
        rng('default')
        N=10;%总类数
        nk=10;%选取的类数
        m1=100;%每类所包含的图片数
        [feank,gndnk]=xuanusps(fea,gnd,N,nk,m1);
        fea=im2double(feank);%将数据归一化到0-1之间
        gnd=gndnk+1;%变成1-10，而不是0-9
        A=fea';%
        nclass=length(unique(gnd));
    elseif dataiter==2
        rng('default')
        load('COIL20.mat')
        A=fea';
        nclass=length(unique(gnd));

    elseif dataiter==3
        rng('default')
        load('ORL_32x32.mat')
        A=fea';
        nclass=length(unique(gnd));
    elseif dataiter==4
        rng('default')
        load('D1024.mat')
        fea=zeros(size(data));
        [gnd,index]=sort(annotation_data,'ascend');
        fea=data(index,:);
        A=fea';
        nclass=length(unique(gnd));
    else
        rng('default')
        load('DrivFace.mat')
        A=drivFaceD.data;
        A=A';
        label=drivFaceD.name;
        gnd=drivFaceD.nlab;
        nclass=length(unique(gnd));
    end

    for rankiter=1:length(ranknum)
        r=ranknum(rankiter);

        tic
        [err,H_EPRN,rel_change]=EPRN(A,r,maxiter,epsilon);
        t=toc;
        % figure
        % semilogy(err_EPRN)
        % fprintf('Relative square error: %.6f\n', err_EPRN(end));
        % fprintf('Rank of H_est: %d\n', rank(H_EPRN));
        % fprintf('Negative entries in H_est: %d\n', sum(H_EPRN(:) < 0));
        err_EPRN{rankiter,dataiter}=err;
        rel_change_EPRN{rankiter,dataiter}=rel_change;


        [u,s,v]=svds(H_EPRN,r);
        for k4=1:NKN
            labelgntri = kmeans(v,nclass);
            labelgntri = bestMap(gnd,labelgntri);
            %     MIhatgntri = MutualInfo(gnd,labelgntri);
            %     ACgntri= length(find(gnd == labelgntri))/length(gnd);
            result = ClusteringMeasure(gnd,labelgntri);
            MIGNTri(k4)=result(2);
            ACGNTri(k4)=result(1);
            PUR(k4)=result(3);
        end
        meanMIGNT=mean(mean( MIGNTri));
        meanACGNT=mean(mean(ACGNTri));
        meanPUR=mean(mean(PUR));
        stdMIGNT=std2(MIGNTri);
        stdACGNT=std2(ACGNTri);
        stdPUR=std2(PUR);
        err1_EPRN=err_EPRN{rankiter,dataiter};
        re(rankiter,:,dataiter)=[err1_EPRN(end),rank(H_EPRN),sum(H_EPRN(:) < 0),t,meanACGNT,stdACGNT,meanMIGNT,stdMIGNT,meanPUR,stdPUR];%存储rse,rank,nne

    end
    save('reEPRN.mat','re','err_EPRN','rel_change_EPRN')
end

