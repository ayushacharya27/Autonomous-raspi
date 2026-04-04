#define BUF_SIZE 32

const int m1 = 3;
const int m2 = 5;
const int m3 = 6;
const int m4 = 9;

int pwm_val = 130;

char buffer[BUF_SIZE];
int bufIndex = 0;

unsigned long lastCmdTime = 0;
const int timeout = 300; // ms safety stop

void setup()
{
  Serial.begin(115200);

  pinMode(m1, OUTPUT);
  pinMode(m2, OUTPUT);
  pinMode(m3, OUTPUT);
  pinMode(m4, OUTPUT);
}

void loop()
{
  readSerial();

  // Safety stop if commands stop coming
  if (millis() - lastCmdTime > timeout)
  {
    stop_motors();
  }
}

void readSerial()
{
  while (Serial.available())
  {
    char c = Serial.read();

    if (c == '\n')
    {
      buffer[bufIndex] = '\0';
      processCommand(buffer);
      bufIndex = 0;
    }
    else
    {
      if (bufIndex < BUF_SIZE - 1)
      {
        buffer[bufIndex++] = c;
      }
    }
  }
}

void processCommand(char *cmd)
{
  int x, y;

  if (sscanf(cmd, "%d,%d", &x, &y) == 2)
  {
    lastCmdTime = millis();


    if (y > 10)
      left();
    else if (y < -10)
      right();
    else if (x > 10)
      forward();
    else if (x < -10)
      back();
    else
      stop_motors();
  }
}

void forward()
{
  analogWrite(m2, pwm_val);
  analogWrite(m1, 0);
  analogWrite(m4, pwm_val);
  analogWrite(m3, 0);
}

void back()
{
  analogWrite(m1, pwm_val);
  analogWrite(m2, 0);
  analogWrite(m3, pwm_val);
  analogWrite(m4, 0);
}

void left()
{
  analogWrite(m1, pwm_val);
  analogWrite(m2, 0);
  analogWrite(m4, pwm_val);
  analogWrite(m3, 0);
}

void right()
{
  analogWrite(m2, pwm_val);
  analogWrite(m1, 0);
  analogWrite(m3, pwm_val);
  analogWrite(m4, 0);
}

void stop_motors()
{
  analogWrite(m1, 0);
  analogWrite(m2, 0);
  analogWrite(m3, 0);
  analogWrite(m4, 0);
}