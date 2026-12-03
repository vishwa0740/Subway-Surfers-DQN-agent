import time
import pyautogui as pag
pag.FAILSAFE=False#to prevent rouge scripts
pag.PAUSE=0.01#10ms to terminate rouge scripts using pag
A={0:None,1:'left',2:'right',3:'up',4:'down'}
def ta(i):
    k=A.get(i,None)#model actions->os level key actions
    if k is not None:
        pag.press(k)
#below actions are for testing purposes
if __name__=="__main__":
    print("Booting in 3 sec...")
    time.sleep(3)
    print("A1-le ft")
    ta(1)
    print("A2-right")
    ta(2)
    
    print("Action test successful")