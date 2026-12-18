#!/bin/awk -f

{
    if(/^MODEL/){
        n=0;
        na=0;
        s0="";
        ch0="";
    }
    if(/^ATOM|^HETATM/){
        s=substr($0,18,10);
        ch=substr($0,22,1);
#        a=substr($0,13,15);
        if(s!=s0)n++;
#        if(ch!=ch0)n=1;
#        if(a!=a0)na++;
        na++
        printf"%s%5d%s%4d %s\n",substr($0,1,6),na,substr($0,12,11),n,substr($0,28);
        s0=s
        ch0=ch
#        a0=a
    }else{
        print
    }
}
